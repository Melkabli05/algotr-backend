import logging

import empyrical
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

logger = logging.getLogger(__name__)

HORIZONS = (1, 5)
CONFIDENCES = (0.95, 0.99)
EWMA_LAMBDA = 0.94
MIN_GARCH_OBS = 120


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily returns of holding today's weights through the history given."""
    aligned = returns[weights.index].dropna()
    return aligned @ weights


def compounded(returns: pd.Series, horizon: int) -> pd.Series:
    """Overlapping `horizon`-day returns."""
    return (1 + returns).rolling(horizon).apply(np.prod, raw=True).dropna() - 1


def ewma_volatility(returns: pd.Series, decay: float = EWMA_LAMBDA) -> pd.Series:
    """RiskMetrics EWMA conditional daily volatility (strictly causal: uses returns up to t-1)."""
    clean = returns.dropna().astype(float)
    if clean.empty:
        return pd.Series(dtype=float)
    var = np.empty(len(clean), dtype=float)
    values = clean.to_numpy()
    var[0] = float(np.var(values[: min(len(values), 20)], ddof=0)) or 1e-8
    for i in range(1, len(values)):
        var[i] = decay * var[i - 1] + (1.0 - decay) * (values[i - 1] ** 2)
    return pd.Series(np.sqrt(np.maximum(var, 1e-12)), index=clean.index)


def garch_volatility(returns: pd.Series) -> tuple[pd.Series, float]:
    """GARCH(1,1) Student-t conditional volatility and 1-step-ahead forecast; EWMA fallback."""
    clean = returns.dropna().astype(float)
    if len(clean) >= MIN_GARCH_OBS and float(clean.std(ddof=1)) > 0:
        try:
            scaled = clean * 100.0
            model = arch_model(scaled, vol="GARCH", p=1, q=1, dist="t", mean="Zero")
            fitted = model.fit(disp="off", show_warning=False)
            if fitted.convergence_flag == 0:
                cond = pd.Series(
                    np.asarray(fitted.conditional_volatility, dtype=float) / 100.0,
                    index=clean.index,
                )
                forecast_var = float(fitted.forecast(horizon=1).variance.iloc[-1, 0])
                next_vol = float(np.sqrt(max(forecast_var, 1e-12)) / 100.0)
                if np.all(np.isfinite(cond.to_numpy())) and np.isfinite(next_vol):
                    return cond, next_vol
        except Exception as exc:
            logger.debug("GARCH(1,1) failed; falling back to EWMA volatility: %s", exc)
    ewma = ewma_volatility(clean)
    if ewma.empty:
        return ewma, 0.0
    return ewma, float(ewma.iloc[-1])


def fhs_value_at_risk(returns: pd.Series, confidence: float, horizon: int = 1) -> dict[str, float]:
    """Filtered Historical Simulation VaR and CVaR using GARCH(1,1) (or EWMA) volatility.

    Standardizes historical returns by conditional volatility, scales standardized residuals
    by the 1-step-ahead conditional volatility forecast, and computes empirical tail quantiles
    (Barone-Adesi et al., 1999). Captures both fat tails and volatility clustering.
    """
    clean = returns.dropna().astype(float)
    if len(clean) < 20 or horizon < 1:
        return {"historical": 0.0, "shortfall": 0.0, "volatility": 0.0}
    cond_vol, next_vol = garch_volatility(clean)
    safe_vol = cond_vol.where(cond_vol > 1e-12)
    z = (clean / safe_vol).dropna()
    if z.empty or next_vol <= 0.0:
        return {"historical": 0.0, "shortfall": 0.0, "volatility": 0.0}
    scaled = z * next_vol * np.sqrt(horizon)
    cutoff = 1.0 - confidence
    threshold = float(np.quantile(scaled, cutoff))
    tail = scaled[scaled <= threshold]
    var = max(-threshold, 0.0)
    cvar = max(-float(tail.mean()), 0.0) if len(tail) else var
    return {"historical": var, "shortfall": cvar, "volatility": next_vol}


def kupiec_pof_test(violations: int, total: int, confidence: float) -> float:
    """Kupiec (1995) Proportion-of-Failures likelihood-ratio test p-value for VaR coverage.

    Returns the p-value for H0: true violation rate equals (1 - confidence). Values < 0.05
    indicate the VaR model systematically under- or over-predicts tail losses.
    """
    if total <= 0 or not (0.0 < confidence < 1.0):
        return 1.0
    p0 = 1.0 - confidence
    p_hat = violations / total
    if p_hat in (0.0, 1.0):
        ll_null = violations * np.log(p0) + (total - violations) * np.log(1.0 - p0)
        ll_alt = 0.0
    else:
        ll_null = violations * np.log(p0) + (total - violations) * np.log(1.0 - p0)
        ll_alt = violations * np.log(p_hat) + (total - violations) * np.log(1.0 - p_hat)
    lr = max(-2.0 * (ll_null - ll_alt), 0.0)
    return float(1.0 - stats.chi2.cdf(lr, df=1))


def value_at_risk(returns: pd.Series, confidence: float, horizon: int) -> dict[str, float]:
    """Loss not exceeded with `confidence` over `horizon` days: historical, normal, and the mean
    loss beyond the historical one (expected shortfall), each as a positive fraction."""
    spans = compounded(returns, horizon)
    cutoff = 1 - confidence
    mean, spread = float(returns.mean()), float(returns.std(ddof=1))
    normal = -(mean * horizon + float(stats.norm.ppf(cutoff)) * spread * np.sqrt(horizon))
    return {
        "historical": max(-float(empyrical.value_at_risk(spans, cutoff=cutoff)), 0.0),
        "parametric": max(normal, 0.0),
        "shortfall": max(-float(empyrical.conditional_value_at_risk(spans, cutoff=cutoff)), 0.0),
    }

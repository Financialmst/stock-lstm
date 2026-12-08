import numpy as np
import pandas as pd

QUOTE_TYPE_SECTORS = {
    "CRYPTOCURRENCY": "Crypto",
    "FUTURE": "Commodities",
    "INDEX": "Index",
    "ETF": "ETF",
}


def fetch_prices(tickers, period="1y"):
    import yfinance as yf
    df = yf.download(tickers, period=period, progress=False, auto_adjust=True)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    df = df[[t for t in tickers if t in df.columns]]
    return df.ffill().dropna()


def fetch_sectors(tickers):
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info
            out[t] = info.get("sector") or QUOTE_TYPE_SECTORS.get(info.get("quoteType"), "Unknown")
        except Exception:
            out[t] = "Unknown"
    return out


def _normalise(weights, n):
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.array(weights, dtype=float)
    if len(w) != n or w.sum() <= 0 or (w < 0).any():
        raise ValueError("weights must be non-negative and match the number of tickers")
    return w / w.sum()


def analyze_portfolio(prices, sectors, weights=None):
    tickers = list(prices.columns)
    n = len(tickers)
    if n < 2:
        raise ValueError("need at least 2 tickers with price data")
    w = _normalise(weights, n)
    returns = prices.pct_change().dropna()
    cov = returns.cov().values * 252
    port_vol = float(np.sqrt(w @ cov @ w))
    asset_vol = {t: round(float(returns[t].std() * np.sqrt(252) * 100), 1) for t in tickers}

    corr = returns.corr()
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((tickers[i], tickers[j], float(corr.iloc[i, j])))
    avg_corr = float(np.mean([p[2] for p in pairs]))

    hhi = float((w ** 2).sum())
    effective_n = 1.0 / hhi
    concentration = (effective_n - 1) / (n - 1)

    sector_weights = {}
    for t, wt in zip(tickers, w):
        s = sectors.get(t, "Unknown")
        sector_weights[s] = sector_weights.get(s, 0.0) + float(wt)
    max_sector = max(sector_weights.values())

    equity = (returns @ w + 1).cumprod()
    max_dd = float(((equity - equity.cummax()) / equity.cummax()).min() * 100)

    corr_term = 1 - min(max(avg_corr, 0.0), 1.0)
    diversification = round(100 * (0.35 * concentration + 0.40 * corr_term + 0.25 * (1 - max_sector)))
    risk_score = round(min(port_vol / 0.40, 1.0) * 100)
    risk_level = "LOW" if risk_score < 33 else "MEDIUM" if risk_score < 66 else "HIGH"

    warnings = []
    for t, wt in zip(tickers, w):
        if wt > 0.40:
            warnings.append(f"{t} is {wt * 100:.0f}% of the portfolio: concentration risk")
    for s, sw in sector_weights.items():
        if sw > 0.50 and s != "Unknown":
            warnings.append(f"{s} is {sw * 100:.0f}% of the portfolio: sector concentration")
    for a, b, c in pairs:
        if c > 0.80:
            warnings.append(f"{a} and {b} are highly correlated ({c:.2f}): they move together")
    for t, v in asset_vol.items():
        if v > 50:
            warnings.append(f"{t} has {v:.0f}% annualised volatility: very high individual risk")
    warnings.append("Correlations change over time and tend to rise in market crashes")
    warnings.append("Prices are in local currency; INR/USD exchange-rate effects are not modelled")

    if diversification >= 66:
        verdict = "Your portfolio is reasonably diversified."
    elif diversification >= 40:
        verdict = "Your portfolio has moderate diversification with some overlap."
    else:
        verdict = "Your portfolio is poorly diversified: holdings are concentrated or move together."
    top = max(zip(tickers, w), key=lambda x: x[1])
    summary = (
        f"{verdict} Risk is {risk_level} (annualised volatility {port_vol * 100:.1f}%). "
        f"Largest holding: {top[0]} at {top[1] * 100:.0f}%."
    )

    return {
        "tickers": tickers,
        "weights": {t: round(float(x), 4) for t, x in zip(tickers, w)},
        "diversification_score": int(diversification),
        "risk_score": int(risk_score),
        "risk_level": risk_level,
        "portfolio_volatility_pct": round(port_vol * 100, 1),
        "max_drawdown_pct": round(max_dd, 1),
        "average_correlation": round(avg_corr, 3),
        "effective_holdings": round(effective_n, 2),
        "sector_exposure": {s: round(v, 4) for s, v in sorted(sector_weights.items(), key=lambda x: -x[1])},
        "asset_volatility_pct": asset_vol,
        "correlation_matrix": {a: {b: round(float(corr.loc[a, b]), 3) for b in tickers} for a in tickers},
        "warnings": warnings,
        "summary": summary,
    }


def run_portfolio(tickers, weights=None, period="1y"):
    prices = fetch_prices(tickers, period)
    sectors = fetch_sectors(list(prices.columns))
    if weights is not None and len(prices.columns) != len(tickers):
        keep = [i for i, t in enumerate(tickers) if t in prices.columns]
        weights = [weights[i] for i in keep]
    return analyze_portfolio(prices, sectors, weights)

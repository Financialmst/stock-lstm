from datetime import datetime, timezone

DISCLAIMER = (
    "Educational and research use only. Not financial advice. "
    "The prediction model has limited reliability on unseen market periods."
)

MODEL_RELIABILITY = 0.4

BULL_WORDS = {"BULLISH", "UP", "UPTREND", "BUY"}
BEAR_WORDS = {"BEARISH", "DOWN", "DOWNTREND", "SELL"}
BULL_REGIMES = {"TRENDING_BULL", "VOLATILE_BULL"}
BEAR_REGIMES = {"TRENDING_BEAR", "VOLATILE_BEAR"}


def _vote(value, positive, negative):
    v = str(value or "").upper()
    if v in positive:
        return 1
    if v in negative:
        return -1
    return 0


def _timeframe_values(result):
    flat = [result.get(k) for k in ("timeframe_short", "timeframe_medium", "timeframe_long")]
    if any(flat):
        return [str(v) for v in flat if v]
    out = []

    def collect(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            for key in ("trend", "signal", "label", "direction"):
                if isinstance(x.get(key), str):
                    out.append(x[key])
                    return
            for v in x.values():
                collect(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                collect(v)

    collect(result.get("timeframes"))
    return out


def _votes(result):
    base = [
        _vote(result.get("direction"), BULL_WORDS, BEAR_WORDS),
        _vote(result.get("trend"), BULL_WORDS, BEAR_WORDS),
        _vote(result.get("technical_trend"), BULL_WORDS, BEAR_WORDS),
        _vote(result.get("market_direction"), BULL_WORDS, BEAR_WORDS),
        _vote(result.get("sentiment"), {"POSITIVE", "BULLISH"}, {"NEGATIVE", "BEARISH"}),
        _vote(result.get("market_regime"), BULL_REGIMES, BEAR_REGIMES),
    ]
    frames = [_vote(v, BULL_WORDS, BEAR_WORDS) for v in _timeframe_values(result)]
    return base + frames


def _bullish_fraction(result):
    b = float(result.get("bullish_probability", 50))
    return b if 0 <= b <= 1 else b / 100


def confidence_report(result, reliability=MODEL_RELIABILITY):
    bull = _bullish_fraction(result)
    adj_bull = 0.5 + (bull - 0.5) * reliability
    votes = [v for v in _votes(result) if v != 0]
    agreement = abs(sum(votes)) / len(votes) if votes else 0.0
    strength = abs(adj_bull - 0.5) * 2 / reliability if reliability else 0.0
    score = round(100 * (0.5 * min(strength, 1.0) + 0.5 * agreement))
    if score >= 65:
        label = "HIGH"
    elif score >= 40:
        label = "MODERATE"
    else:
        label = "LOW"
    note = (
        f"{len(votes)} directional signals counted with {round(agreement * 100)}% agreement. "
        "Raw probabilities are shrunk toward 50% because the model's "
        "walk-forward accuracy is near random."
    )
    return {
        "score": score,
        "label": label,
        "adjusted_bullish_probability": round(adj_bull * 100, 1),
        "adjusted_bearish_probability": round((1 - adj_bull) * 100, 1),
        "signal_agreement_pct": round(agreement * 100),
        "signals_counted": len(votes),
        "note": note,
    }


def generate_warnings(result):
    out = []

    def add(level, message):
        out.append({"level": level, "message": message})

    rsi = result.get("rsi")
    if rsi is not None:
        rsi = float(rsi)
        if rsi >= 70:
            add("caution", f"RSI is {rsi:.0f}: overbought, short-term pullback risk is elevated")
        elif rsi <= 30:
            add("caution", f"RSI is {rsi:.0f}: oversold, a rebound is possible but the downtrend may continue")

    vol = result.get("volatility_percent")
    if vol is not None and float(vol) >= 3:
        add("caution", f"Daily volatility is {float(vol):.1f}%: expect large price swings")

    if str(result.get("risk_level", "")).upper() == "HIGH":
        add("high", "Risk level is HIGH: size any position conservatively")

    regime = str(result.get("market_regime", "")).upper()
    if regime == "VOLATILE_BEAR":
        add("high", "Market regime is VOLATILE_BEAR: falling prices with unstable swings")
    elif regime == "VOLATILE_BULL":
        add("caution", "Market regime is VOLATILE_BULL: uptrend with unstable swings")
    elif regime == "SIDEWAYS":
        add("info", "Market regime is SIDEWAYS: trend signals are less reliable")

    frames = [v.upper() for v in _timeframe_values(result)]
    if any(f in BULL_WORDS for f in frames) and any(f in BEAR_WORDS for f in frames):
        add("caution", "Timeframes disagree: short and long-term trends point in opposite directions")

    decision = str(result.get("decision", "")).upper()
    sentiment = str(result.get("sentiment", "")).upper()
    if decision == "BUY" and sentiment == "NEGATIVE":
        add("caution", "BUY signal conflicts with negative news and social sentiment")
    if decision == "SELL" and sentiment == "POSITIVE":
        add("caution", "SELL signal conflicts with positive news and social sentiment")

    ticker = str(result.get("ticker", "")).upper()
    if ticker.endswith("-USD"):
        add("info", "Crypto trades 24/7 and is far more volatile than equities")
    if ticker.startswith("^"):
        add("info", "Index analysis: an index cannot be bought directly")

    if confidence_report(result)["label"] == "LOW":
        add("caution", "Signal confidence is LOW: the probability is close to 50/50 or the agents disagree")

    add("info", "Model accuracy on unseen periods is close to random; treat this as one input among many")
    return out


def enrich(result):
    out = dict(result)
    out["warnings"] = generate_warnings(result)
    report = confidence_report(result)
    out["confidence_report"] = report
    decision = str(result.get("decision", "")).upper()
    if report["label"] == "LOW" and decision in ("BUY", "SELL"):
        out["adjusted_decision"] = "HOLD"
        out["adjusted_decision_reason"] = "Raw " + decision + " signal downgraded because confidence is LOW"
    else:
        out["adjusted_decision"] = decision or "HOLD"
        out["adjusted_decision_reason"] = "Confidence is not low, raw decision kept"
    out["disclaimer"] = DISCLAIMER
    out["data_as_of"] = result.get("fetched_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out

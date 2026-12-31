#!/usr/bin/env python3
"""
AntiHunt daily probability model.
Independent of the original AntiHunt learning and Spike Watch.

FUNCTION A — 90% BOUNDARIES
Finds upper and lower levels independently, using historical sessions whose
market conditions resemble the current setup.

Conditions use information available at the start of each historical session:
- Opening gap from the previous session close.
- Previous session range.
- Recent five-session volatility.
- Day of week.

No fixed normal range, fixed boundary distance, or maximum price distance
is imposed. Upper and lower levels are calculated independently.

FUNCTION B — FIRST TOUCH
Keeps the separate first-touch calculation adapted from the existing
Wheat Monitor order_odds_pct() logic. Wheat Monitor files are not modified.

The model records predictions and grades them in its own separate log.
It does not automatically change its own methodology.

Modes:
- Default: dry run; no sending and no saving.
- --scheduled: GitHub Actions only; sends and records.

"""

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

IL = ZoneInfo("Asia/Jerusalem")
ROOT = Path(__file__).resolve().parent

LOG_NAME = "antihunt_probability_log.json"
ARCHIVE_NAME = "zw_hourly_archive.csv"
TICKER = "ZW=F"

TICK = 0.25
PROB = 0.90

LIVE_WINDOW = 120
SHADOW_WINDOW = 250

SPREAD_C = 0.5
SESSION_START = 3 * 60
SESSION_END = 21 * 60 + 20

SEND_FROM = dtime(3, 14)
SEND_BEFORE = dtime(4, 0)
DATA_WAIT_UNTIL = dtime(3, 50)

MIN_DAY_BARS = 12
MAX_GAP = 0.025
MIN_RESOLVED = 150
CALIB_N = 30
BASIS_TOL = 0.005
GIVE_UP_DAYS = 10

# Similarity calculation settings.
# These control statistical weighting, not price boundaries.
MIN_EFFECTIVE_DAYS = 20

MONITOR_STATE_FILE = Path("wheat_monitor_state.json")

# Percentage moves from the 03:00 entry shown in the alert table.
TABLE_THRESHOLDS = (0.50, 0.75, 1.00, 1.50, 1.75, 2.00, 2.50)
SIMILARITY_BANDWIDTH_FLOOR = 0.10


# ── data ─────────────────────────────────────────────────────────────────────

def to_il(df):
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close"]].dropna().astype(float)

    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx

    df.index = idx.tz_convert(IL)
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_archive(path=None):
    df = pd.read_csv(path or ROOT / ARCHIVE_NAME, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return to_il(df)


def download(period, interval):
    import yfinance as yf

    # Yahoo sometimes returns nothing for a short period (31.12.2026: 5d of
    # 15m). Ask once more with a longer one before giving up.
    periods = [period, "1mo"] if period == "5d" else [period]

    for p in periods:
        df = yf.download(
            TICKER,
            period=p,
            interval=interval,
            auto_adjust=False,
            progress=False,
        )

        if df is not None and not df.empty:
            return to_il(df)

        print(f"Yahoo returned no {interval} data for {TICKER} (period={p})")

    raise ValueError(f"Yahoo returned no {interval} data for {TICKER}")


def merge(old, new):
    both = pd.concat([old, new])
    return both[~both.index.duplicated(keep="last")].sort_index()


def session(df, day):
    """Bars of one Israel date starting inside 03:00–21:20."""
    d = df[df.index.date == day]
    m = d.index.hour * 60 + d.index.minute
    return d[(m >= SESSION_START) & (m < SESSION_END)]


def day_problem(w):
    if len(w) == 0 or (w.index[0].hour, w.index[0].minute) != (3, 0):
        return "no 03:00 bar"

    if len(w) < MIN_DAY_BARS:
        return f"only {len(w)} hourly bars"

    if len(w) > 1:
        gaps = np.abs(w.Open.values[1:] / w.Close.values[:-1] - 1)
        if (gaps > MAX_GAP).any():
            return "price gap over 2.5% (likely contract switch)"

    return None


def history_days(hourly, before):
    """Usable completed weekdays before `before`."""
    m = hourly.index.hour * 60 + hourly.index.minute
    s = hourly[(m >= SESSION_START) & (m < SESSION_END)]

    good = []
    skipped = 0

    for day, w in s.groupby(s.index.date):
        if day >= before or day.weekday() > 4:
            continue

        if day_problem(w):
            skipped += 1
        else:
            good.append((day, w))

    return good, skipped


# ── FUNCTION A: market-context similarity and boundaries ─────────────────────

def context_features(days, index):
    """
    Features known at the opening of session index.

    No information from the session being predicted is used in its own
    context features.
    """
    if index <= 0:
        return None

    previous = days[index - 1][1]
    current = days[index][1]

    previous_close = float(previous.Close.iloc[-1])
    current_open = float(current.Open.iloc[0])

    if previous_close <= 0 or current_open <= 0:
        return None

    opening_gap = current_open / previous_close - 1.0

    previous_range = (
        float(previous.High.max()) - float(previous.Low.min())
    ) / previous_close

    returns = []

    start = max(1, index - 5)
    for j in range(start, index):
        prior_close = float(days[j - 1][1].Close.iloc[-1])
        this_close = float(days[j][1].Close.iloc[-1])

        if prior_close > 0:
            returns.append(this_close / prior_close - 1.0)

    if not returns:
        return None

    recent_volatility = float(np.mean(np.abs(returns)))

    weekday = days[index][0].weekday()
    weekday_angle = 2.0 * math.pi * weekday / 5.0

    return np.array(
        [
            opening_gap,
            previous_range,
            recent_volatility,
            math.sin(weekday_angle),
            math.cos(weekday_angle),
        ],
        dtype=float,
    )


def current_context(days, entry):
    """
    Current day's context, using the latest completed historical session
    and today's actual 03:00 entry.
    """
    if not days:
        return None

    previous = days[-1][1]
    previous_close = float(previous.Close.iloc[-1])

    if previous_close <= 0 or entry <= 0:
        return None

    opening_gap = entry / previous_close - 1.0

    previous_range = (
        float(previous.High.max()) - float(previous.Low.min())
    ) / previous_close

    returns = []
    start = max(1, len(days) - 5)

    for j in range(start, len(days)):
        prior_close = float(days[j - 1][1].Close.iloc[-1])
        this_close = float(days[j][1].Close.iloc[-1])

        if prior_close > 0:
            returns.append(this_close / prior_close - 1.0)

    if not returns:
        return None

    recent_volatility = float(np.mean(np.abs(returns)))

    # Today's weekday is not inferred from price data.
    today = datetime.now(IL).date()
    weekday_angle = 2.0 * math.pi * today.weekday() / 5.0

    return np.array(
        [
            opening_gap,
            previous_range,
            recent_volatility,
            math.sin(weekday_angle),
            math.cos(weekday_angle),
        ],
        dtype=float,
    )


def weighted_quantile(values, weights, quantile):
    """Weighted empirical quantile."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    values = values[valid]
    weights = weights[valid]

    if len(values) == 0:
        raise ValueError("No valid observations for weighted quantile")

    order = np.argsort(values)
    values = values[order]
    weights = weights[order]

    cumulative = np.cumsum(weights)
    threshold = quantile * cumulative[-1]

    position = int(np.searchsorted(cumulative, threshold, side="left"))
    position = min(position, len(values) - 1)

    return float(values[position])


def similarity_weights(features, target):
    """
    Robustly scale features and calculate similarity weights.

    All usable observations in the selected historical window are considered.
    Similar days receive more weight; dissimilar days receive less weight.
    """
    matrix = np.asarray(features, dtype=float)
    target = np.asarray(target, dtype=float)

    if matrix.ndim != 2 or len(matrix) == 0:
        raise ValueError("No historical context features available")

    median = np.nanmedian(matrix, axis=0)
    mad = np.nanmedian(np.abs(matrix - median), axis=0)

    # Robust scale; fallback to standard deviation where MAD is zero.
    scale = 1.4826 * mad
    std = np.nanstd(matrix, axis=0)

    scale = np.where(scale > 1e-12, scale, std)
    scale = np.where(scale > 1e-12, scale, 1.0)

    distances = np.sqrt(
        np.mean(((matrix - target) / scale) ** 2, axis=1)
    )

    finite = np.isfinite(distances)
    if not finite.any():
        raise ValueError("Could not calculate historical similarity")

    positive = distances[finite & (distances > 0)]

    if len(positive):
        bandwidth = float(np.median(positive))
    else:
        bandwidth = SIMILARITY_BANDWIDTH_FLOOR

    bandwidth = max(bandwidth, SIMILARITY_BANDWIDTH_FLOOR)

    weights = np.exp(-0.5 * (distances / bandwidth) ** 2)
    weights[~finite] = 0.0

    total = float(weights.sum())
    if total <= 0:
        raise ValueError("Historical similarity weights are empty")

    weights /= total

    effective_n = 1.0 / float(np.sum(weights ** 2))

    return weights, distances, effective_n


def boundaries(days, entry, window, target_context=None):
    """
    Independently calculate upper and lower 90% touch boundaries.

    A historical upper excursion is the maximum high above that day's
    03:00 open. A lower excursion is the maximum low below that open.

    The 10th percentile of excursion distance corresponds to a 90% empirical
    touch criterion. Each side is calculated independently.
    """
    if len(days) < 2:
        raise ValueError("Not enough history to calculate boundaries")

    use = days[-window:]

    if target_context is None:
        target_context = current_context(days, entry)

    if target_context is None:
        raise ValueError("Could not calculate current market context")

    features = []
    up = []
    down = []
    valid_days = []

    # Context for each historical day is calculated from earlier sessions.
    # The day being measured never contributes to its own context.
    first_global_index = len(days) - len(use)

    for local_index, (day, bars) in enumerate(use):
        global_index = first_global_index + local_index

        feature = context_features(days, global_index)
        if feature is None:
            continue

        opening = float(bars.Open.iloc[0])
        if opening <= 0:
            continue

        upper_excursion = float(bars.High.max()) / opening - 1.0
        lower_excursion = 1.0 - float(bars.Low.min()) / opening

        if not (
            np.isfinite(upper_excursion)
            and np.isfinite(lower_excursion)
            and upper_excursion >= 0
            and lower_excursion >= 0
        ):
            continue

        features.append(feature)
        up.append(upper_excursion)
        down.append(lower_excursion)
        valid_days.append(day)

    if len(features) < MIN_EFFECTIVE_DAYS:
        raise ValueError(
            f"Only {len(features)} usable comparable-history observations"
        )

    weights, distances, effective_n = similarity_weights(
        features, target_context
    )

    if effective_n < MIN_EFFECTIVE_DAYS:
        raise ValueError(
            "Insufficient effective comparable history "
            f"(effective sample size {effective_n:.1f}; "
            f"minimum {MIN_EFFECTIVE_DAYS})"
        )

    # At least 90% of the weighted historical sessions reached these
    # distances. No fixed price-distance cap is applied.
    up_distance = weighted_quantile(up, weights, 1.0 - PROB)
    down_distance = weighted_quantile(down, weights, 1.0 - PROB)

    # Round toward entry so rounding does not demand a farther touch.
    upper = math.floor(entry * (1.0 + up_distance) / TICK + 1e-9) * TICK
    lower = math.ceil(entry * (1.0 - down_distance) / TICK - 1e-9) * TICK

    # Weighted historical touch frequencies at the selected levels.
    upper_hit = np.asarray(up) >= (upper / entry - 1.0 - 1e-12)
    lower_hit = np.asarray(down) >= (1.0 - lower / entry - 1e-12)

    upper_frequency = float(np.sum(weights * upper_hit))
    lower_frequency = float(np.sum(weights * lower_hit))

    return {
        "window": window,
        "days_used": len(valid_days),
        "effective_sample_size": round(effective_n, 1),
        "upper": upper,
        "lower": lower,
        "upper_freq_in_window": round(upper_frequency, 4),
        "lower_freq_in_window": round(lower_frequency, 4),
        "first_day": str(valid_days[0]),
        "last_day": str(valid_days[-1]),
        "method": "market_context_weighted_90pct",
    }


def threshold_table(days, entry, window, target_context=None):
    """
    Weighted history table of +/-t% moves from the 03:00 entry.

    Uses the same window, the same market-context weights and the same
    03:00-21:20 session bars as boundaries(). Percentages are shares of
    the weighted comparable days:
      up_first / down_first : that level was reached in an earlier hourly
                              bar than the other (or the other never was)
      both                  : both levels reached at some point in the day
      either                : at least one level reached
    A day where both levels are reached inside the same hourly bar has an
    unknown order: it counts in both/either, never in up_first/down_first,
    and its share is returned as same_bar.
    """
    use = days[-window:]
    first_global_index = len(days) - len(use)

    if target_context is None:
        target_context = current_context(days, entry)

    if target_context is None:
        raise ValueError("Could not calculate current market context")

    features = []
    day_bars = []

    for local_index, (day, bars) in enumerate(use):
        feature = context_features(days, first_global_index + local_index)
        if feature is None:
            continue

        opening = float(bars.Open.iloc[0])
        if opening <= 0:
            continue

        features.append(feature)
        day_bars.append((opening, bars.High.values, bars.Low.values))

    if len(features) < MIN_EFFECTIVE_DAYS:
        raise ValueError("Not enough history for threshold table")

    weights, _, _ = similarity_weights(features, target_context)

    rows = []

    for t in TABLE_THRESHOLDS:
        up_first = down_first = both = either = same_bar = 0.0

        for weight, (opening, highs, lows) in zip(weights, day_bars):
            up_hits = highs >= opening * (1.0 + t / 100.0) - 1e-9
            dn_hits = lows <= opening * (1.0 - t / 100.0) + 1e-9

            iu = int(np.argmax(up_hits)) if up_hits.any() else None
            idn = int(np.argmax(dn_hits)) if dn_hits.any() else None

            if iu is None and idn is None:
                continue

            either += weight

            if iu is not None and idn is not None:
                both += weight

                if iu == idn:
                    same_bar += weight
                elif iu < idn:
                    up_first += weight
                else:
                    down_first += weight

            elif iu is not None:
                up_first += weight
            else:
                down_first += weight

        rows.append(
            {
                "threshold_pct": t,
                "up_first": round(float(up_first), 4),
                "down_first": round(float(down_first), 4),
                "both": round(float(both), 4),
                "either": round(float(either), 4),
                "same_bar": round(float(same_bar), 4),
            }
        )

    return rows


def close_direction(days, entry, window, target_context=None):
    """
    Weighted history: did the day close (last 03:00-21:20 bar) above or
    below its 03:00 open? Same window and market-context weights as
    boundaries() and threshold_table().
    """
    use = days[-window:]
    first_global_index = len(days) - len(use)

    if target_context is None:
        target_context = current_context(days, entry)

    if target_context is None:
        raise ValueError("Could not calculate current market context")

    features = []
    moves = []

    for local_index, (day, bars) in enumerate(use):
        feature = context_features(days, first_global_index + local_index)
        if feature is None:
            continue

        opening = float(bars.Open.iloc[0])
        if opening <= 0:
            continue

        features.append(feature)
        moves.append(float(bars.Close.iloc[-1]) - opening)

    if len(features) < MIN_EFFECTIVE_DAYS:
        raise ValueError("Not enough history for close direction")

    weights, _, _ = similarity_weights(features, target_context)

    up = sum(w for w, mv in zip(weights, moves) if mv > 0)
    down = sum(w for w, mv in zip(weights, moves) if mv < 0)

    return {
        "up": round(float(up), 4),
        "down": round(float(down), 4),
        "flat": round(float(1.0 - up - down), 4),
    }


# ── FUNCTION B: separate first-touch calculation ─────────────────────────────

def first_touch_counts(o, h, l, c, spans, tgt_d, stop_d):
    """Same-bar hits are excluded from resolved first-touch results."""
    gaps = np.abs(o[1:] / c[:-1] - 1.0) * 100.0
    bad = np.concatenate([[False], gaps > MAX_GAP * 100])

    n = {
        "target": 0,
        "stop": 0,
        "same_bar": 0,
        "neither": 0,
    }

    for i, j in spans:
        if j > len(o) or bad[i + 1:j].any():
            continue

        e = o[i]

        for side in (1, -1):
            hi, lo = h[i:j], l[i:j]

            if side == 1:
                t_hit = hi >= e + tgt_d
                s_hit = lo <= e - stop_d
            else:
                t_hit = lo <= e - tgt_d
                s_hit = hi >= e + stop_d

            ti = int(np.argmax(t_hit)) if t_hit.any() else None
            si = int(np.argmax(s_hit)) if s_hit.any() else None

            if ti is None and si is None:
                n["neither"] += 1
            elif ti is not None and ti == si:
                n["same_bar"] += 1
            elif si is None or (ti is not None and ti < si):
                n["target"] += 1
            else:
                n["stop"] += 1

    return n


def order_odds(days, current, lower, upper):
    """Return TARGET/upper-first percentage, or None if insufficient cases."""
    if not (lower < current < upper) or not days:
        return None, {}

    bars = pd.concat([w for _, w in days])

    spans = []
    i = 0

    for _, w in days:
        spans.append((i, i + len(w)))
        i += len(w)

    n = first_touch_counts(
        bars.Open.values,
        bars.High.values,
        bars.Low.values,
        bars.Close.values,
        spans,
        upper - current,
        current - lower,
    )

    resolved = n["target"] + n["stop"]

    probability = (
        int(round(100.0 * n["target"] / resolved))
        if resolved >= MIN_RESOLVED
        else None
    )

    return probability, n


def touch_order(bars, lower, upper):
    """UPPER / LOWER / AMBIGUOUS / NEITHER."""
    for hi, lo in zip(bars.High.values, bars.Low.values):
        upper_hit = hi >= upper
        lower_hit = lo <= lower

        if upper_hit or lower_hit:
            if upper_hit and lower_hit:
                return "AMBIGUOUS"
            return "UPPER" if upper_hit else "LOWER"

    return "NEITHER"


# ── prediction ───────────────────────────────────────────────────────────────

def monitor_daily_direction(today):
    """
    The wheat monitor's own daily closing direction (UP/DOWN vs the day's
    open) and its confidence, read from wheat_monitor_state.json, which the
    monitor writes at ~03:06 IL. Returns None unless that state was saved
    today, so a stale call is never shown as today's.
    """
    try:
        state = json.loads(MONITOR_STATE_FILE.read_text())
        checked = datetime.fromisoformat(state["last_check"]).astimezone(IL)
        direction = state.get("last_direction")
        confidence = state.get("last_confidence")

        if checked.date() != today:
            return None
        if direction not in ("UP", "DOWN") or confidence is None:
            return None

        return {
            "direction": direction,
            "confidence": round(float(confidence), 4),
            "checked_at": checked.strftime("%H:%M"),
        }
    except Exception as exc:
        print(f"Monitor daily direction unavailable: {exc}")
        return None


def build_prediction(hourly, intraday, day, feed_msg=""):
    w = session(intraday, day)

    if len(w) == 0 or (w.index[0].hour, w.index[0].minute) != (3, 0):
        raise ValueError("the 03:00 IL 15-minute bar is not available")

    entry = float(w.Open.iloc[0])
    current = float(w.Close.iloc[-1])

    days, skipped = history_days(hourly, day)

    if len(days) < 2:
        raise ValueError("not enough usable history")

    target_context = current_context(days, entry)

    live = boundaries(
        days,
        entry,
        LIVE_WINDOW,
        target_context=target_context,
    )

    shadow = boundaries(
        days,
        entry,
        SHADOW_WINDOW,
        target_context=target_context,
    )

    already = touch_order(w, live["lower"], live["upper"])

    try:
        table = threshold_table(
            days,
            entry,
            LIVE_WINDOW,
            target_context=target_context,
        )
    except Exception as exc:
        print(f"Threshold table unavailable: {exc}")
        table = None

    monitor_dir = monitor_daily_direction(day)

    try:
        close_dir = close_direction(
            days,
            entry,
            LIVE_WINDOW,
            target_context=target_context,
        )
    except Exception as exc:
        print(f"Close direction unavailable: {exc}")
        close_dir = None

    # Threshold levels already reached today, before this alert.
    table_touched = []
    if table:
        day_high = float(w.High.max())
        day_low = float(w.Low.min())

        for row in table:
            t = row["threshold_pct"]
            if day_high >= entry * (1.0 + t / 100.0) - 1e-9:
                table_touched.append(f"+{t:.2f}%")
            if day_low <= entry * (1.0 - t / 100.0) + 1e-9:
                table_touched.append(f"-{t:.2f}%")

    probability, counts = (None, {})

    if already == "NEITHER":
        probability, counts = order_odds(
            days,
            current,
            live["lower"],
            live["upper"],
        )

    return {
        "date": str(day),
        "entry": entry,
        "current_price": current,

        "upper": live["upper"],
        "upper_probability": PROB,

        "lower": live["lower"],
        "lower_probability": PROB,

        "touched_before_alert": already,
        "threshold_table": table,
        "close_direction": close_dir,
        "monitor_direction": monitor_dir,
        "threshold_touched_before_alert": table_touched,

        "p_target_first_pct": probability,
        "p_stop_first_pct": (
            None if probability is None else 100 - probability
        ),

        "odds_counts": counts,

        "model_window": live,
        "shadow_250": shadow,

        "data_quality": {
            "usable_history_days": len(days),
            "skipped_history_days": skipped,
            "latest_15m_bar_il": w.index[-1].isoformat(),
            "feed_check": feed_msg,
        },

        "outcome": None,
    }


# ── grading + learning ───────────────────────────────────────────────────────

def grade(rec, hourly, today):
    """Fill rec['outcome'] once. Never re-grade."""
    if rec.get("outcome") is not None:
        return False

    day = datetime.strptime(rec["date"], "%Y-%m-%d").date()

    if day >= today:
        return False

    w = session(hourly, day)
    why = day_problem(w)

    if not why and abs(w.Open.iloc[0] / rec["entry"] - 1) > BASIS_TOL:
        why = "03:00 price in history differs over 0.5% from recorded entry"

    if why:
        if (today - day).days < GIVE_UP_DAYS:
            return False

        rec["outcome"] = {
            "status": "NO_DATA",
            "reason": why,
            "bars": len(w),
        }
        return True

    def one(lower, upper):
        first = touch_order(w, lower, upper)

        return {
            "upper_hit": bool(w.High.max() >= upper),
            "lower_hit": bool(w.Low.min() <= lower),
            "first": first,
            "ambiguous_same_hourly_bar": first == "AMBIGUOUS",
        }

    out = one(rec["lower"], rec["upper"])

    pre = rec.get("touched_before_alert", "NEITHER")

    if pre != "NEITHER":
        out["first"] = pre
        out["ambiguous_same_hourly_bar"] = False

    shadow = rec["shadow_250"]

    out.update(
        status="GRADED",
        high=float(w.High.max()),
        low=float(w.Low.min()),
        bars=len(w),
        shadow_250=one(shadow["lower"], shadow["upper"]),
    )

    rec["outcome"] = out
    return True


def wilson(k, n, z=1.96):
    p = k / n

    mid = (p + z * z / (2 * n)) / (1 + z * z / n)

    half = (
        z
        * math.sqrt(
            p * (1 - p) / n + z * z / (4 * n * n)
        )
        / (1 + z * z / n)
    )

    return [
        round(max(0.0, mid - half), 3),
        round(min(1.0, mid + half), 3),
    ]


def learning_report(records):
    graded = [
        r for r in records
        if (r.get("outcome") or {}).get("status") == "GRADED"
    ]

    last = graded[-CALIB_N:]

    rep = {
        "graded_total": len(graded),
        "rolling_n": len(last),
        "required": CALIB_N,
        "status": "INSUFFICIENT",
        "model_window": LIVE_WINDOW,
    }

    odds = [
        r for r in graded
        if r.get("p_target_first_pct") is not None
        and r["outcome"]["first"] in ("UPPER", "LOWER")
    ][-CALIB_N:]

    if odds:
        errors = [
            (
                r["p_target_first_pct"] / 100
                - (r["outcome"]["first"] == "UPPER")
            ) ** 2
            for r in odds
        ]

        rep["first_touch"] = {
            "n": len(odds),
            "brier": round(float(np.mean(errors)), 4),
            "coin_flip_brier": 0.25,
            "mean_stated_target_first": round(
                float(np.mean([
                    r["p_target_first_pct"] for r in odds
                ])) / 100,
                3,
            ),
            "observed_target_first": round(
                float(np.mean([
                    r["outcome"]["first"] == "UPPER"
                    for r in odds
                ])),
                3,
            ),
            "enough_data": len(odds) >= CALIB_N,
        }

    if not last:
        return rep

    n = len(last)

    for label, source in (
        ("live_120", lambda r: r["outcome"]),
        ("shadow_250", lambda r: r["outcome"]["shadow_250"]),
    ):
        block = {}

        for side in ("upper", "lower"):
            hits = sum(
                bool(source(r)[side + "_hit"])
                for r in last
            )

            ci = wilson(hits, n)

            block[side] = {
                "hit_rate": round(hits / n, 3),
                "ci95": ci,
                "90_inside_ci": ci[0] <= PROB <= ci[1],
            }

        rep[label] = block

    if n >= CALIB_N:
        ok = all(
            rep["live_120"][side]["90_inside_ci"]
            for side in ("upper", "lower")
        )

        rep["status"] = "NOT_REJECTED" if ok else "MISCALIBRATED"

        miss = {
            key: sum(
                abs(rep[key][side]["hit_rate"] - PROB)
                for side in ("upper", "lower")
            ) / 2
            for key in ("live_120", "shadow_250")
        }

        if miss["live_120"] - miss["shadow_250"] >= 0.05:
            rep["proposal"] = (
                "250-day window was closer to 90% over the last "
                "30 graded days. Proposal only; the model is unchanged."
            )

    return rep


def update_learning(log):
    report = learning_report(log["records"])
    log["learning"] = report

    proposals = log.setdefault("proposals", [])

    if "proposal" in report and (
        not proposals
        or report["graded_total"] - proposals[-1]["graded_total"] >= CALIB_N
    ):
        proposals.append({
            "graded_total": report["graded_total"],
            "text": report["proposal"],
        })


# ── message ──────────────────────────────────────────────────────────────────

def format_alert(prediction, report):
    upper_distance = prediction["upper"] - prediction["entry"]
    lower_distance = prediction["entry"] - prediction["lower"]

    lines = [
        "ANTI HUNT — DAILY PROBABILITY SETUP",
        "",
        f"Date: {prediction['date']}",
        f"Entry: {prediction['entry']:.2f}c (03:00 IL)",
        f"Current price: {prediction['current_price']:.2f}c",
        "",
        f"TARGET / UPPER BOUNDARY: {prediction['upper']:.2f}c "
        f"(+{upper_distance:.2f}c)",
        "Estimated probability of being reached: 90%",
        "",
        f"STOP / LOWER BOUNDARY: {prediction['lower']:.2f}c "
        f"(-{lower_distance:.2f}c)",
        "Estimated probability of being reached: 90%",
        "",
    ]

    close_dir = prediction.get("close_direction")
    monitor_dir = prediction.get("monitor_direction")

    if monitor_dir:
        below_above = "below" if monitor_dir["direction"] == "DOWN" else "above"
        lines += [
            f"Daily direction ({monitor_dir['checked_at']} IL wheat monitor): "
            f"{monitor_dir['direction']} "
            f"{monitor_dir['confidence'] * 100:.0f}% model confidence "
            f"— closing {below_above} open price "
            f"{prediction['entry']:.2f}c",
            "",
        ]
    elif close_dir:
        if close_dir["up"] >= close_dir["down"]:
            lean, lean_p = "UP", close_dir["up"]
        else:
            lean, lean_p = "DOWN", close_dir["down"]

        lines += [
            f"Open price: {prediction['entry']:.2f}c | "
            f"Close direction vs open (21:20 IL): "
            f"{lean} {lean_p * 100:.0f}% probability "
            f"(UP {close_dir['up'] * 100:.0f}% / "
            f"DOWN {close_dir['down'] * 100:.0f}%)",
            "",
        ]

    table = prediction.get("threshold_table")

    if table:
        lines.append("Move from entry (share of comparable days):")

        # Telegram sends with parse_mode=HTML, so <pre> gives a
        # fixed-width font and the columns line up.
        table_rows = [
            f"{'Move':<6}{'Up 1st':>8}{'Down 1st':>10}"
            f"{'Both':>7}{'Either':>8}"
        ]

        for row in table:
            table_rows.append(
                f"{row['threshold_pct']:.2f}%".ljust(6)
                + f"{row['up_first'] * 100:.0f}%".rjust(8)
                + f"{row['down_first'] * 100:.0f}%".rjust(10)
                + f"{row['both'] * 100:.0f}%".rjust(7)
                + f"{row['either'] * 100:.0f}%".rjust(8)
            )

        lines.append("<pre>" + "\n".join(table_rows) + "</pre>")

        same_bar = max(row["same_bar"] for row in table)
        lines.append(
            "First-touch order is unknown when both levels fall in one "
            f"hourly bar (up to {same_bar * 100:.0f}% of days); those "
            "days count in both/either only."
        )

        touched = prediction.get("threshold_touched_before_alert") or []
        if touched:
            lines.append(
                "Already reached before this alert: "
                + ", ".join(touched)
                + " (table is from the 03:00 entry)."
            )

        lines.append("")

    lines.append("Boundary selection: historical market-context similarity.")

    pre = prediction["touched_before_alert"]

    if pre != "NEITHER":
        lines.append({
            "UPPER": "UPPER boundary was ALREADY REACHED before this alert.",
            "LOWER": "LOWER boundary was ALREADY REACHED before this alert.",
            "AMBIGUOUS": "BOTH boundaries touched in one bar before this alert.",
        }[pre])

        lines.append("No first-touch odds today.")

    elif prediction["p_target_first_pct"] is None:
        lines.append(
            "TARGET FIRST / STOP FIRST: not available "
            "(not enough resolved history)."
        )

    else:
        lines += [
            f"TARGET FIRST: {prediction['p_target_first_pct']}%",
            f"STOP FIRST: {prediction['p_stop_first_pct']}%",
        ]

        counts = prediction["odds_counts"]
        total = sum(counts.values())

        lines.append(
            f"(from {counts['target'] + counts['stop']} of {total} "
            f"history cases; {counts['same_bar']} order unknown, "
            f"{counts['neither']} neither)"
        )

    lines += ["", "Prediction period: 03:00–21:20 Israel time."]

    model = prediction["model_window"]

    lines.append(
        f"Comparable history: {model['days_used']} days; "
        f"effective sample size: {model['effective_sample_size']}."
    )

    if report["status"] == "INSUFFICIENT":
        lines.append(
            f"WARNING: not yet checked live "
            f"({report['rolling_n']}/{CALIB_N} graded days)."
        )

    elif report["status"] == "MISCALIBRATED":
        lines.append(
            "WARNING: last 30 graded days do NOT match the stated 90%."
        )

    if min(upper_distance, lower_distance) < 4 * SPREAD_C:
        lines.append(
            f"WARNING: a boundary is under 4x the ~{SPREAD_C}c spread."
        )

    if report.get("proposal"):
        lines.append(report["proposal"])

    return "\n".join(lines)


# ── log + git claim ──────────────────────────────────────────────────────────

def load_log(root):
    # A damaged log raises; history is never silently replaced.
    log = json.loads(
        (Path(root) / LOG_NAME).read_text(encoding="utf-8")
    )

    if not isinstance(log.get("records"), list):
        raise ValueError("log has no records list")

    return log


def save_log(root, log):
    temporary = Path(root) / (LOG_NAME + ".tmp")

    temporary.write_text(
        json.dumps(log, indent=2),
        encoding="utf-8",
    )

    os.replace(temporary, Path(root) / LOG_NAME)


def git(root, *args, check=True):
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
    )

    if check and result.returncode:
        raise RuntimeError(
            f"git {' '.join(args)}: {result.stderr.strip()}"
        )

    return result


def sync_and_commit(
    root,
    branch,
    change,
    message,
    attempts=6,
):
    """Compare-and-swap update of the separate probability log."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError(
            "refusing git reset outside GitHub Actions"
        )

    for attempt in range(attempts):
        git(root, "fetch", "origin", branch)
        git(root, "reset", "--hard", f"origin/{branch}")

        log = load_log(root)

        if change(log) is False:
            return False

        save_log(root, log)

        git(root, "add", LOG_NAME)

        if git(
            root,
            "diff",
            "--cached",
            "--quiet",
            check=False,
        ).returncode == 0:
            return False

        git(root, "commit", "-m", f"{message} [skip ci]")

        pushed = git(
            root,
            "push",
            "origin",
            f"HEAD:{branch}",
            check=False,
        )

        if pushed.returncode == 0:
            return True

        time.sleep(2 * (attempt + 1))

    raise RuntimeError("could not push the probability log")


def find(log, day):
    return next(
        (record for record in log["records"] if record["date"] == day),
        None,
    )


def deliver(root, branch, pred, send, now_fn, run_id=""):
    """Claim date, send once, then record delivery result."""
    day = pred["date"]

    def claim(log):
        if find(log, day):
            return False

        record = dict(
            pred,
            delivery={
                "status": "claimed",
                "run_id": run_id,
                "claimed_at": now_fn().isoformat(),
            },
        )

        log["records"].append(record)

    if not sync_and_commit(
        root,
        branch,
        claim,
        f"antihunt probability: claim {day}",
    ):
        print(f"{day} already claimed by another run; nothing sent.")
        return "duplicate"

    log = load_log(root)
    report = log.get("learning") or learning_report(log["records"])

    if now_fn().time() >= SEND_BEFORE:
        status = "not_sent_after_cutoff"

    else:
        try:
            status = (
                "sent"
                if send(format_alert(pred, report))
                else "send_failed"
            )

        except Exception as exc:
            print(f"send error: {exc}")
            status = "send_failed"

    def record_result(log):
        find(log, day)["delivery"].update(
            status=status,
            finished_at=now_fn().isoformat(),
        )

    sync_and_commit(
        root,
        branch,
        record_result,
        f"antihunt probability: {status} {day}",
    )

    return status


def grade_and_save(root, branch, hourly, today):
    def change(log):
        changed = [
            grade(record, hourly, today)
            for record in log["records"]
        ]

        if not any(changed):
            return False

        update_learning(log)

    sync_and_commit(
        root,
        branch,
        change,
        "antihunt probability: grade outcomes",
    )


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    scheduled = "--scheduled" in sys.argv

    now_fn = lambda: datetime.now(IL)
    now = now_fn()
    today = now.date()

    # Read-only import from existing AntiHunt code.
    import anti_hunt_filter_v5_SPIKE_WATCH_SETUP_RECOMMENDATION_PRICES as ah

    branch = os.environ.get("GITHUB_REF_NAME", "main")

    if scheduled:
        if today.weekday() > 4 or today in ah.HOLIDAYS:
            print(f"{today}: weekend or exchange holiday. Nothing sent.")
            return 0

        git(ROOT, "fetch", "origin", branch)

        if os.environ.get("GITHUB_ACTIONS") == "true":
            git(ROOT, "reset", "--hard", f"origin/{branch}")

        existing = find(load_log(ROOT), str(today))

        if existing:
            status = existing["delivery"]["status"]
            print(f"{today} already handled: {status}.")
            return 0 if status == "sent" else 1

        if now.time() < SEND_FROM:
            print("Before 03:15 IL. Nothing sent.")
            return 0

        if now.time() >= SEND_BEFORE:
            print(
                "::error::After 04:00 IL and no probability alert today. "
                "No late alert."
            )
            return 1

    while True:
        try:
            hourly = merge(
                load_archive(),
                download("730d", "1h"),
            )

            intraday = download("5d", "15m")

            ok, feed_msg = ah.front_month_feed_check(
                intraday.tz_convert("UTC")
            )

            print(f"FEED GUARD | {feed_msg}")

            if not ok:
                raise ValueError(f"feed guard: {feed_msg}")

            day = today

            if not scheduled:
                # Dry run: use the latest date with a 03:00 bar.
                available = [
                    stamp.date()
                    for stamp in intraday.index
                    if (stamp.hour, stamp.minute) == (3, 0)
                ]

                if not available:
                    raise ValueError("no 03:00 bar found in intraday data")

                day = max(available)

            prediction = build_prediction(
                hourly,
                intraday,
                day,
                feed_msg,
            )

            break

        except Exception as exc:
            print(f"Data not ready: {exc}")

            if not scheduled or now_fn().time() >= DATA_WAIT_UNTIL:
                print(
                    "::error::No usable data; "
                    "no probability alert sent."
                )
                return 1

            time.sleep(180)

    if not scheduled:
        log = load_log(ROOT)

        print("DRY RUN: nothing sent, nothing saved.\n")
        print(
            format_alert(
                prediction,
                learning_report(log["records"]),
            )
        )

        return 0

    # Grading failure must not prevent today's alert.
    grading_failed = False

    try:
        grade_and_save(
            ROOT,
            branch,
            hourly,
            today,
        )

    except Exception as exc:
        print(f"::error::grading failed: {exc}")
        grading_failed = True

    status = deliver(
        ROOT,
        branch,
        prediction,
        ah.send_telegram_alert,
        now_fn,
        os.environ.get("GITHUB_RUN_ID", ""),
    )

    print(f"RESULT: {status}")

    if status in ("send_failed", "not_sent_after_cutoff") or grading_failed:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""AntiHunt daily probability setup. Independent of Spike Watch and Wheat Monitor.

Function A (boundaries): from the last 120 usable trading days, how far did price
travel above / below the 03:00 IL open during 03:00-21:20 IL? The boundary is the
distance reached on at least 90% of those days (each side separately).

Function B (which first): copied from weekly_range_engine.order_odds_pct().
Kept: cent distances, pooled BUY/SELL geometry, same-bar hits excluded, unresolved
windows excluded, 150 minimum, 2.5% gap filter.
Adapted: (1) windows start at the 03:00 IL bar, not 19:00 Chicago; (2) windows end
before 21:20 IL the same day, not after 95 hourly bars; (3) recent Yahoo hourly bars
are added to zw_hourly_archive.csv in memory (the file is never written).

Learning: separate log (antihunt_probability_log.json). It reports and proposes only.

Modes: --scheduled (send + record, GitHub Actions only), default = dry run.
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
SESSION_START, SESSION_END = 3 * 60, 21 * 60 + 20   # minutes after midnight IL
SEND_FROM, SEND_BEFORE = dtime(3, 14), dtime(4, 0)
DATA_WAIT_UNTIL = dtime(3, 50)
MIN_DAY_BARS = 12
MAX_GAP = 0.025
MIN_RESOLVED = 150
CALIB_N = 30
BASIS_TOL = 0.005
GIVE_UP_DAYS = 10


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
    return to_il(yf.download(TICKER, period=period, interval=interval,
                             auto_adjust=False, progress=False))


def merge(old, new):
    both = pd.concat([old, new])
    return both[~both.index.duplicated(keep="last")].sort_index()


def session(df, day):
    """Bars of one Israel date that start inside 03:00-21:20."""
    d = df[df.index.date == day]
    m = d.index.hour * 60 + d.index.minute
    return d[(m >= SESSION_START) & (m < SESSION_END)]


def day_problem(w):
    if len(w) == 0 or (w.index[0].hour, w.index[0].minute) != (3, 0):
        return "no 03:00 bar"
    if len(w) < MIN_DAY_BARS:
        return f"only {len(w)} hourly bars"
    if len(w) > 1 and (np.abs(w.Open.values[1:] / w.Close.values[:-1] - 1) > MAX_GAP).any():
        return "price gap over 2.5% (likely contract switch)"
    return None


def history_days(hourly, before):
    """Usable completed weekdays before `before`: list of (date, bars), plus skipped count."""
    m = hourly.index.hour * 60 + hourly.index.minute
    s = hourly[(m >= SESSION_START) & (m < SESSION_END)]
    good, skipped = [], 0
    for day, w in s.groupby(s.index.date):
        if day >= before or day.weekday() > 4:
            continue
        if day_problem(w):
            skipped += 1
        else:
            good.append((day, w))
    return good, skipped


# ── Function A ───────────────────────────────────────────────────────────────
def boundaries(days, entry, window):
    use = days[-window:]
    up = np.array([w.High.max() / w.Open.iloc[0] - 1 for _, w in use])
    down = np.array([1 - w.Low.min() / w.Open.iloc[0] for _, w in use])
    du = float(np.quantile(up, 1 - PROB, method="lower"))
    dd = float(np.quantile(down, 1 - PROB, method="lower"))
    # Round toward the entry so rounding never lowers the touch frequency.
    upper = math.floor(entry * (1 + du) / TICK + 1e-9) * TICK
    lower = math.ceil(entry * (1 - dd) / TICK - 1e-9) * TICK
    return {
        "window": window, "days_used": len(use), "upper": upper, "lower": lower,
        "upper_freq_in_window": round(float((up >= upper / entry - 1 - 1e-12).mean()), 4),
        "lower_freq_in_window": round(float((down >= 1 - lower / entry - 1e-12).mean()), 4),
        "first_day": str(use[0][0]), "last_day": str(use[-1][0]),
    }


# ── Function B ───────────────────────────────────────────────────────────────
def first_touch_counts(o, h, l, c, spans, tgt_d, stop_d):
    """spans = [(start, end_exclusive)]. Same counting rules as order_odds_pct()."""
    gaps = np.abs(o[1:] / c[:-1] - 1.0) * 100.0
    bad = np.concatenate([[False], gaps > MAX_GAP * 100])
    n = {"target": 0, "stop": 0, "same_bar": 0, "neither": 0}
    for i, j in spans:
        if j > len(o) or bad[i + 1:j].any():
            continue
        e = o[i]
        for side in (1, -1):
            hi, lo = h[i:j], l[i:j]
            if side == 1:
                t_hit, s_hit = hi >= e + tgt_d, lo <= e - stop_d
            else:
                t_hit, s_hit = lo <= e - tgt_d, hi >= e + stop_d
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
    """(TARGET/upper-first % or None, counts)."""
    if not (lower < current < upper) or not days:
        return None, {}
    bars = pd.concat([w for _, w in days])
    spans, i = [], 0
    for _, w in days:
        spans.append((i, i + len(w)))
        i += len(w)
    n = first_touch_counts(bars.Open.values, bars.High.values, bars.Low.values,
                           bars.Close.values, spans, upper - current, current - lower)
    res = n["target"] + n["stop"]
    return (int(round(100.0 * n["target"] / res)) if res >= MIN_RESOLVED else None), n


def touch_order(bars, lower, upper):
    """UPPER / LOWER / AMBIGUOUS / NEITHER for the first boundary touched."""
    for hi, lo in zip(bars.High.values, bars.Low.values):
        u, d = hi >= upper, lo <= lower
        if u or d:
            return "AMBIGUOUS" if u and d else ("UPPER" if u else "LOWER")
    return "NEITHER"


# ── prediction ───────────────────────────────────────────────────────────────
def build_prediction(hourly, intraday, day, feed_msg=""):
    w = session(intraday, day)
    if len(w) == 0 or (w.index[0].hour, w.index[0].minute) != (3, 0):
        raise ValueError("the 03:00 IL 15-minute bar is not available")
    entry, current = float(w.Open.iloc[0]), float(w.Close.iloc[-1])
    days, skipped = history_days(hourly, day)
    if not days:
        raise ValueError("no usable history")
    live = boundaries(days, entry, LIVE_WINDOW)
    shadow = boundaries(days, entry, SHADOW_WINDOW)
    already = touch_order(w, live["lower"], live["upper"])
    p, counts = (None, {})
    if already == "NEITHER":
        p, counts = order_odds(days, current, live["lower"], live["upper"])
    return {
        "date": str(day), "entry": entry, "current_price": current,
        "upper": live["upper"], "upper_probability": PROB,
        "lower": live["lower"], "lower_probability": PROB,
        "touched_before_alert": already,
        "p_target_first_pct": p,
        "p_stop_first_pct": None if p is None else 100 - p,
        "odds_counts": counts,
        "model_window": live, "shadow_250": shadow,
        "data_quality": {
            "usable_history_days": len(days), "skipped_history_days": skipped,
            "latest_15m_bar_il": w.index[-1].isoformat(), "feed_check": feed_msg,
        },
        "outcome": None,
    }


# ── grading + learning ───────────────────────────────────────────────────────
def grade(rec, hourly, today):
    """Fill rec['outcome'] once. Returns True if it changed. Never re-grades."""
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
        rec["outcome"] = {"status": "NO_DATA", "reason": why, "bars": len(w)}
        return True

    def one(lower, upper):
        first = touch_order(w, lower, upper)
        return {"upper_hit": bool(w.High.max() >= upper), "lower_hit": bool(w.Low.min() <= lower),
                "first": first, "ambiguous_same_hourly_bar": first == "AMBIGUOUS"}

    out = one(rec["lower"], rec["upper"])
    pre = rec.get("touched_before_alert", "NEITHER")
    if pre != "NEITHER":                       # 15m bars at alert time are finer
        out["first"] = pre
        out["ambiguous_same_hourly_bar"] = False
    s = rec["shadow_250"]
    out.update(status="GRADED", high=float(w.High.max()), low=float(w.Low.min()),
               bars=len(w), shadow_250=one(s["lower"], s["upper"]))
    rec["outcome"] = out
    return True


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)]


def learning_report(records):
    graded = [r for r in records if (r.get("outcome") or {}).get("status") == "GRADED"]
    last = graded[-CALIB_N:]
    rep = {"graded_total": len(graded), "rolling_n": len(last), "required": CALIB_N,
           "status": "INSUFFICIENT", "model_window": LIVE_WINDOW}
    odds = [r for r in graded if r.get("p_target_first_pct") is not None
            and r["outcome"]["first"] in ("UPPER", "LOWER")][-CALIB_N:]
    if odds:
        err = [(r["p_target_first_pct"] / 100 - (r["outcome"]["first"] == "UPPER")) ** 2 for r in odds]
        rep["first_touch"] = {
            "n": len(odds), "brier": round(float(np.mean(err)), 4), "coin_flip_brier": 0.25,
            "mean_stated_target_first": round(float(np.mean([r["p_target_first_pct"] for r in odds])) / 100, 3),
            "observed_target_first": round(float(np.mean([r["outcome"]["first"] == "UPPER" for r in odds])), 3),
            "enough_data": len(odds) >= CALIB_N,
        }
    if not last:
        return rep
    n = len(last)
    for label, src in (("live_120", lambda r: r["outcome"]), ("shadow_250", lambda r: r["outcome"]["shadow_250"])):
        block = {}
        for side in ("upper", "lower"):
            k = sum(bool(src(r)[side + "_hit"]) for r in last)
            ci = wilson(k, n)
            block[side] = {"hit_rate": round(k / n, 3), "ci95": ci, "90_inside_ci": ci[0] <= PROB <= ci[1]}
        rep[label] = block
    if n >= CALIB_N:
        ok = all(rep["live_120"][s]["90_inside_ci"] for s in ("upper", "lower"))
        rep["status"] = "NOT_REJECTED" if ok else "MISCALIBRATED"
        miss = {k: sum(abs(rep[k][s]["hit_rate"] - PROB) for s in ("upper", "lower")) / 2
                for k in ("live_120", "shadow_250")}
        if miss["live_120"] - miss["shadow_250"] >= 0.05:
            rep["proposal"] = ("250-day window was closer to 90% over the last 30 graded days. "
                               "Proposal only; the model is unchanged.")
    return rep


def update_learning(log):
    rep = learning_report(log["records"])
    log["learning"] = rep
    prior = log.setdefault("proposals", [])
    if "proposal" in rep and (not prior or rep["graded_total"] - prior[-1]["graded_total"] >= CALIB_N):
        prior.append({"graded_total": rep["graded_total"], "text": rep["proposal"]})


# ── message ──────────────────────────────────────────────────────────────────
def format_alert(p, rep):
    up_c, dn_c = p["upper"] - p["entry"], p["entry"] - p["lower"]
    L = ["ANTI HUNT — DAILY PROBABILITY SETUP", "",
         f"Date: {p['date']}", f"Entry: {p['entry']:.2f}c (03:00 IL)",
         f"Current price: {p['current_price']:.2f}c", "",
         f"TARGET / UPPER BOUNDARY: {p['upper']:.2f}c (+{up_c:.2f}c)",
         "Estimated probability of being reached: 90%", "",
         f"STOP / LOWER BOUNDARY: {p['lower']:.2f}c (-{dn_c:.2f}c)",
         "Estimated probability of being reached: 90%", ""]
    pre = p["touched_before_alert"]
    if pre != "NEITHER":
        L.append({"UPPER": "UPPER boundary was ALREADY REACHED before this alert.",
                  "LOWER": "LOWER boundary was ALREADY REACHED before this alert.",
                  "AMBIGUOUS": "BOTH boundaries touched in one bar before this alert."}[pre])
        L.append("No first-touch odds today.")
    elif p["p_target_first_pct"] is None:
        L.append("TARGET FIRST / STOP FIRST: not available (not enough resolved history).")
    else:
        L += [f"TARGET FIRST: {p['p_target_first_pct']}%", f"STOP FIRST: {p['p_stop_first_pct']}%"]
        c = p["odds_counts"]
        total = sum(c.values())
        L.append(f"(from {c['target'] + c['stop']} of {total} history cases; "
                 f"{c['same_bar']} order unknown, {c['neither']} neither)")
    L += ["", "Prediction period: 03:00–21:20 Israel time."]
    if p["model_window"]["days_used"] < LIVE_WINDOW:
        L.append(f"WARNING: only {p['model_window']['days_used']} history days (need {LIVE_WINDOW}).")
    if rep["status"] == "INSUFFICIENT":
        L.append(f"WARNING: not yet checked live ({rep['rolling_n']}/{CALIB_N} graded days).")
    elif rep["status"] == "MISCALIBRATED":
        L.append("WARNING: last 30 days do NOT match the stated 90%.")
    if min(up_c, dn_c) < 4 * SPREAD_C:
        L.append(f"WARNING: a boundary is under 4x the ~{SPREAD_C}c spread.")
    if rep.get("proposal"):
        L.append(rep["proposal"])
    return "\n".join(L)


# ── log + git claim ──────────────────────────────────────────────────────────
def load_log(root):
    # A damaged log raises: never replace history with an empty file.
    log = json.loads((Path(root) / LOG_NAME).read_text(encoding="utf-8"))
    if not isinstance(log.get("records"), list):
        raise ValueError("log has no records list")
    return log


def save_log(root, log):
    tmp = Path(root) / (LOG_NAME + ".tmp")
    tmp.write_text(json.dumps(log, indent=2), encoding="utf-8")
    os.replace(tmp, Path(root) / LOG_NAME)


def git(root, *args, check=True):
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r


def sync_and_commit(root, branch, change, message, attempts=6):
    """Compare-and-swap on the remote branch: reset to its tip, apply `change`, push
    (no merge, no force). A rejected push starts over from the new tip.
    `change(log)` returning False means nothing to do. Returns True if pushed."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("refusing git reset outside GitHub Actions")
    for attempt in range(attempts):
        git(root, "fetch", "origin", branch)
        git(root, "reset", "--hard", f"origin/{branch}")
        log = load_log(root)
        if change(log) is False:
            return False
        save_log(root, log)
        git(root, "add", LOG_NAME)
        if git(root, "diff", "--cached", "--quiet", check=False).returncode == 0:
            return False
        git(root, "commit", "-m", f"{message} [skip ci]")
        if git(root, "push", "origin", f"HEAD:{branch}", check=False).returncode == 0:
            return True
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("could not push the probability log")


def find(log, day):
    return next((r for r in log["records"] if r["date"] == day), None)


def deliver(root, branch, pred, send, now_fn, run_id=""):
    """Claim the date (pushed) -> send once -> record the result."""
    day = pred["date"]

    def claim(log):
        if find(log, day):
            return False
        rec = dict(pred, delivery={"status": "claimed", "run_id": run_id,
                                   "claimed_at": now_fn().isoformat()})
        log["records"].append(rec)

    if not sync_and_commit(root, branch, claim, f"antihunt probability: claim {day}"):
        print(f"{day} already claimed by another run; nothing sent.")
        return "duplicate"

    rep = load_log(root).get("learning") or learning_report(load_log(root)["records"])
    if now_fn().time() >= SEND_BEFORE:
        status = "not_sent_after_cutoff"
    else:
        try:
            status = "sent" if send(format_alert(pred, rep)) else "send_failed"
        except Exception as exc:
            print(f"send error: {exc}")
            status = "send_failed"

    def result(log):
        find(log, day)["delivery"].update(status=status, finished_at=now_fn().isoformat())

    sync_and_commit(root, branch, result, f"antihunt probability: {status} {day}")
    return status


def grade_and_save(root, branch, hourly, today):
    def change(log):
        changed = [grade(r, hourly, today) for r in log["records"]]
        if not any(changed):
            return False
        update_learning(log)

    sync_and_commit(root, branch, change, "antihunt probability: grade outcomes")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    scheduled = "--scheduled" in sys.argv
    now_fn = lambda: datetime.now(IL)
    now = now_fn()
    today = now.date()
    # Reused read-only from the existing AntiHunt file (its main() does not run on import).
    import anti_hunt_filter_v5_SPIKE_WATCH_SETUP_RECOMMENDATION_PRICES as ah
    branch = os.environ.get("GITHUB_REF_NAME", "main")

    if scheduled:
        if today.weekday() > 4 or today in ah.HOLIDAYS:
            print(f"{today}: weekend or exchange holiday. Nothing sent.")
            return 0
        git(ROOT, "fetch", "origin", branch)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            git(ROOT, "reset", "--hard", f"origin/{branch}")
        rec = find(load_log(ROOT), str(today))
        if rec:
            status = rec["delivery"]["status"]
            print(f"{today} already handled: {status}.")
            # An unfinished claim means delivery is unknown: report it, do not resend.
            return 0 if status == "sent" else 1
        if now.time() < SEND_FROM:
            print("Before 03:15 IL. Nothing sent.")
            return 0
        if now.time() >= SEND_BEFORE:
            print("::error::After 04:00 IL and no probability alert today. No late alert.")
            return 1

    while True:
        try:
            hourly = merge(load_archive(), download("730d", "1h"))
            intraday = download("5d", "15m")
            ok, feed_msg = ah.front_month_feed_check(
                intraday.tz_convert("UTC"))
            print(f"FEED GUARD | {feed_msg}")
            if not ok:
                raise ValueError(f"feed guard: {feed_msg}")
            day = today
            if not scheduled:   # dry run works at any hour: use the latest date with a 03:00 bar
                day = max(t.date() for t in intraday.index if (t.hour, t.minute) == (3, 0))
            pred = build_prediction(hourly, intraday, day, feed_msg)
            break
        except Exception as exc:
            print(f"Data not ready: {exc}")
            if not scheduled or now_fn().time() >= DATA_WAIT_UNTIL:
                print("::error::No usable data; no probability alert sent.")
                return 1
            time.sleep(180)

    if not scheduled:
        log = load_log(ROOT)
        print("DRY RUN: nothing sent, nothing saved.\n")
        print(format_alert(pred, learning_report(log["records"])))
        return 0

    # Grading problems must not block today's alert.
    grading_failed = False
    try:
        grade_and_save(ROOT, branch, hourly, today)
    except Exception as exc:
        print(f"::error::grading failed: {exc}")
        grading_failed = True

    status = deliver(ROOT, branch, pred, ah.send_telegram_alert, now_fn,
                     os.environ.get("GITHUB_RUN_ID", ""))
    print(f"RESULT: {status}")
    if status in ("send_failed", "not_sent_after_cutoff") or grading_failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

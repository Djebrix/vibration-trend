"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file from MAKEFUN_INPUT_DIR (default /input)
and writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Standard library only; deterministic.
Method (log-amplitude domain, robust medians throughout):
  1. split off low inactive floor readings (largest log-value gap),
  2. rules A/B for insufficient_data on the active readings,
  3. flag isolated glitches (deviant from both agreeing neighbours) for
     levels only; a reading whose immediate neighbours deviate the same
     way is a feature (a spike peak), not a glitch; glitch timestamps
     still count for rules A/B/C,
  4. O(n) segmented fits (two-constant = step, constant+line = rise);
     a step also needs its 70th-percentile levels to move, so a drift in
     how often a low recurring level occurs cannot fake a step; a rise
     also needs its post-segment median above baseline, so a two-point
     tail cannot masquerade as a slow rise,
  5. spike check via a sustained peak + recovery toward baseline, with the
     elevation required to cluster in time (not scattered transients);
     the peak must clear 0.45 log so a 1.4x restart transient cannot
     qualify, and end/pre levels use 70th percentiles so a low recurring
     level cannot drag them down,
  6. onset: for a step the earliest of the fit split, the latest good
     split and the smoothed-curve crossing (ramps start before the fit
     split); for a rise the smoothed-curve crossing, capped by the
     latest good split (the fit split is early-biased on accelerating
     rises and late-biased on two-stage ones, the crossing sits between
     them),
  7. a candidate change that cannot be confirmed falls through to the
     rule C tail check, then no_change (an unconfirmed spurious change
     is not insufficient_data), and rule C tails the check.
  Noise scale is the shorth (shortest-half) sigma of the early window,
  so a recurring low operating level inflates neither the effect gates
  nor the crossing thresholds.
"""
import json
import math
import os
from bisect import bisect_left, bisect_right

FLOOR_GAP = 0.4    # min log gap that can separate the inactive floor
FLOOR_ABS = 0.3    # floor cluster must sit below this absolute value
FLOOR_RATIO = 0.7  # ... and below this fraction of the active median
GLITCH_DEV = 0.35  # log deviation from both neighbour medians = glitch
GLITCH_AGREE = 0.25  # neighbour medians must agree this closely to flag
EFFECT_MIN = 0.15  # min log level change that counts as real
IMP_MIN = 0.15     # min relative SSE improvement over a flat fit
RISE_BEATS = 0.80  # rise fit must beat step fit by this factor to win
LATE_FRAC = 0.15   # onset: latest split within this SSE fraction of best
LATE_WIN = 30      # ... and within this many readings of the best split
SPIKE_PEAK = 0.45  # min log peak above baseline for a spike (beats 1.4x)
SPIKE_SPAN = 1.5   # min days of clustered elevation for a spike
SPIKE_COUNT = 3    # min elevated readings in one cluster for a spike
SPIKE_GAP = 10.0   # max days between elevated readings in one cluster


def med(a):
    b = sorted(a)
    n = len(b)
    if n == 0:
        return 0.0
    h = n // 2
    return b[h] if n % 2 else (b[h - 1] + b[h]) * 0.5


def pct(a, q):
    b = sorted(a)
    if not b:
        return 0.0
    return b[min(len(b) - 1, int(q * (len(b) - 1)))]


def mad_sigma(a, centre):
    return 1.4826 * med([abs(z - centre) for z in a])


def shorth_sigma(a):
    """Sigma from the shortest interval holding half the sample: robust
    when the early window mixes two recurring operating levels, where a
    plain MAD would report the level gap as noise."""
    s = sorted(a)
    n = len(s)
    if n < 4:
        return mad_sigma(a, med(a))
    h = n // 2
    w = min(s[i + h] - s[i] for i in range(n - h))
    return w / 1.35


def active_mask(v):
    """True for readings above the low inactive floor, if one exists."""
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    gaps = []
    for i in range(n - 1):
        a, b = sv[i], sv[i + 1]
        if a > 0 and b > 0:
            gaps.append((math.log(b / a), i))
    gaps.sort(key=lambda g: -g[0])
    for g, i in gaps:
        if g < FLOOR_GAP:
            break
        lo = sv[i]
        if lo > FLOOR_ABS:
            continue
        # median of the upper cluster, read off the sorted array
        m = n - i - 1
        h = i + 1 + m // 2
        hi_med = sv[h] if m % 2 else (sv[h - 1] + sv[h]) * 0.5
        if lo >= FLOOR_RATIO * hi_med:
            continue
        return [x > lo for x in v]
    return [True] * n


def glitch_flags(y):
    """Isolated readings deviating from the medians on both sides. The two
    side medians must agree, so step edges and ramps are never flagged, and
    edge readings (one neighbour only) are never flagged: a lone reading at
    the very start or end cannot be proven isolated. A reading whose
    immediate neighbours deviate the same way is a feature (a spike peak
    or a ramp point), not a glitch."""
    n = len(y)
    bad = [False] * n
    for i in range(n):
        l = y[max(0, i - 4):i]
        r = y[i + 1:i + 5]
        if l and r:
            lm, rm = med(l), med(r)
            if abs(lm - rm) <= GLITCH_AGREE:
                c = (lm + rm) * 0.5
                d = y[i] - c
                if abs(d) > GLITCH_DEV:
                    same = False
                    for j in (i - 1, i + 1):
                        if 0 <= j < n and (y[j] - c) * d > 0 \
                                and abs(y[j] - c) > GLITCH_DEV:
                            same = True
                    bad[i] = not same
    return bad


def roll_med(y, w=2):
    return [med(y[max(0, i - w):min(len(y), i + w + 1)]) for i in range(len(y))]


def prefix(t, y):
    m = len(y)
    s1 = [0.0] * (m + 1)
    s2 = [0.0] * (m + 1)
    st = [0.0] * (m + 1)
    stt = [0.0] * (m + 1)
    sty = [0.0] * (m + 1)
    t0 = t[0] if m else 0.0
    for i in range(m):
        u = t[i] - t0
        s1[i + 1] = s1[i] + y[i]
        s2[i + 1] = s2[i] + y[i] * y[i]
        st[i + 1] = st[i] + u
        stt[i + 1] = stt[i] + u * u
        sty[i + 1] = sty[i] + u * y[i]
    return s1, s2, st, stt, sty


def sse_const(s1, s2, a, b):
    n = b - a
    if n <= 0:
        return 0.0
    s = s1[b] - s1[a]
    v = (s2[b] - s2[a]) - s * s / n
    return v if v > 0 else 0.0


def line_params(s1, st, stt, sty, a, b):
    """Least-squares line over [a, b); returns (slope, intercept) in the
    shifted time coordinate used by prefix(), or None if degenerate."""
    n = b - a
    if n < 3:
        return None
    su = st[b] - st[a]
    sy = s1[b] - s1[a]
    suu = stt[b] - stt[a]
    suy = sty[b] - sty[a]
    den = n * suu - su * su
    if den <= 1e-12:
        return None
    sl = (n * suy - su * sy) / den
    return sl, (sy - sl * su) / n


def sse_line(s1, s2, st, stt, sty, a, b):
    n = b - a
    if n < 3:
        return sse_const(s1, s2, a, b)
    lp = line_params(s1, st, stt, sty, a, b)
    if lp is None:
        return sse_const(s1, s2, a, b)
    sl, ic = lp
    sy = s1[b] - s1[a]
    suy = sty[b] - sty[a]
    syy = s2[b] - s2[a]
    v = syy - ic * sy - sl * suy
    return v if v > 0 else 0.0


def confirmed(ta, onset):
    """Confirmation: >=6 strictly before onset spanning >=10d, >=7 at/after
    spanning >=14d, on the full active timestamps (glitches included)."""
    pre = [x for x in ta if x < onset]
    post = [x for x in ta if x >= onset]
    return (len(pre) >= 6 and len(post) >= 7 and pre and post
            and pre[-1] - pre[0] >= 10.0 and post[-1] - post[0] >= 14.0)


def first_exceedance(tc, yc, base, delta):
    """First persistent crossing of base+delta on raw values; onset =
    bracketing midpoint."""
    for i in range(len(yc)):
        if yc[i] > base + delta:
            nxt = yc[i:i + 5]
            if sum(1 for z in nxt if z > base + delta) >= 3 or len(nxt) < 3:
                if i == 0:
                    return tc[0]
                return (tc[i - 1] + tc[i]) / 2.0
    return None


def rm_crossing(tc, rm, thr):
    """First crossing of the smoothed curve above thr that is still up
    3-10 and 10-17 days later (kills transients and short humps). A window
    with no readings (a sampling gap) is judged on the next few readings
    after the window, not on the final value: a gap right after a
    transient is not evidence the level stayed up. Only the start of each
    above-threshold run is tested, so a long run costs one check, not one
    per reading; window bounds come from bisect, keeping this O(n log n)
    even for 30000 points."""
    n = len(rm)
    prev_up = False
    for i in range(n):
        up = rm[i] > thr
        if up and not prev_up:
            ok = True
            for a, b in ((3.0, 10.0), (10.0, 17.0)):
                lo = bisect_left(tc, tc[i] + a)
                hi = bisect_right(tc, tc[i] + b)
                win = rm[lo:hi]
                if not win:
                    win = rm[hi:hi + 3]
                if win:
                    if med(win) <= thr:
                        ok = False
                        break
                elif rm[-1] <= thr:
                    ok = False
                    break
            if ok:
                return (tc[i - 1] + tc[i]) / 2.0 if i > 0 else tc[0]
        prev_up = up
    return None


def tail_rule_c(ta, tc, yc, gl, base, delta):
    """Rule C: 2-5 elevated readings only at the very end, <7 days from the
    midpoint between the last pre-departure active time and the first
    elevated tail time. Returns True when C triggers insufficient_data."""
    tail = []
    for i in range(len(tc) - 1, -1, -1):
        if gl[i]:
            continue
        if yc[i] > base + delta:
            tail.append(i)
        else:
            break
    if not (2 <= len(tail) <= 5):
        return False
    if med([yc[i] for i in tail]) - base < 0.20:
        return False
    t_first = tc[tail[-1]]
    # an earlier sustained elevation means a return to a high regime, not C
    pre_rm = roll_med([yc[i] for i in range(len(tc)) if tc[i] < t_first])
    if pre_rm and max(pre_rm) > base + delta:
        return False
    t_pre = max([x for x in ta if x < t_first], default=None)
    if t_pre is None:
        return False
    return ta[-1] - (t_pre + t_first) / 2.0 < 7.0


def classify(t, v):
    act = active_mask(v)
    ta = [t[i] for i in range(len(t)) if act[i]]
    va = [v[i] for i in range(len(t)) if act[i]]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]
    gl = glitch_flags(y)
    tc = [ta[i] for i in range(len(ta)) if not gl[i]]
    yc = [y[i] for i in range(len(y)) if not gl[i]]
    if len(tc) < 15:
        return "insufficient_data", None
    rm = roll_med(yc)
    rm1 = roll_med(yc, w=1)
    early = yc[:max(3, len(yc) // 5)]
    base = med(early)
    sig = shorth_sigma(early)
    delta_lo = min(0.35, max(EFFECT_MIN, 1.5 * sig))
    delta_hi = max(0.20, 2.0 * sig)
    s1, s2, st, stt, sty = prefix(tc, yc)
    m = len(yc)
    flat = sse_const(s1, s2, 0, m)
    if flat <= 0:
        return "no_change", None

    def valid(k):
        return tc[k - 1] - tc[0] >= 10.0 and tc[-1] - tc[k] >= 14.0

    best_step = (1e18, -1)
    best_rise = (1e18, -1)
    for k in range(6, m - 6):
        if not valid(k):
            continue
        ss = sse_const(s1, s2, 0, k) + sse_const(s1, s2, k, m)
        if ss < best_step[0]:
            best_step = (ss, k)
        sr = sse_const(s1, s2, 0, k) + sse_line(s1, s2, st, stt, sty, k, m)
        if sr < best_rise[0]:
            best_rise = (sr, k)
    if best_step[1] < 0:
        # no split satisfies the confirmation shape: no change can be
        # confirmed, so only rule C (tail) can still apply
        if tail_rule_c(ta, tc, yc, gl, base, delta_lo):
            return "insufficient_data", None
        return "no_change", None
    ks = best_step[1]
    pre_med = med(yc[:ks])
    post_med = med(yc[ks:])
    step_d = post_med - pre_med
    step_d_q = pct(yc[ks:], 0.7) - pct(yc[:ks], 0.7)
    res = [yc[i] - (pre_med if i < ks else post_med) for i in range(m)]
    rres = mad_sigma(res, med(res))
    step_ok = (step_d >= max(EFFECT_MIN, 1.5 * rres)
               and step_d_q >= max(EFFECT_MIN, 1.5 * rres)
               and (flat - best_step[0]) / flat >= IMP_MIN)
    # spike: sustained peak well above baseline, end back near baseline,
    # elevation clustered in time (one contiguous bump, not transients).
    # End/pre levels use 70th percentiles so a low recurring level cannot
    # drag them down and fake a cluster.
    peak = max(roll_med(yc, w=1))
    end_level = pct(yc[-max(3, len(yc) // 7):], 0.7)
    pre_spike = pct(yc[:ks], 0.7)
    if (peak - pre_spike >= max(SPIKE_PEAK, delta_lo)
            and end_level - pre_spike < 0.5 * (peak - pre_spike)):
        elev = [i for i in range(len(yc)) if yc[i] > end_level + delta_lo]
        clusters = []
        for i in elev:
            if clusters and tc[i] - tc[clusters[-1][-1]] <= SPIKE_GAP:
                clusters[-1].append(i)
            else:
                clusters.append([i])
        big = [c for c in clusters
               if len(c) >= SPIKE_COUNT
               and tc[c[-1]] - tc[c[0]] >= SPIKE_SPAN]
        if big:
            onset = first_exceedance(tc, yc, pre_spike, delta_lo)
            if onset is not None and confirmed(ta, onset):
                return "spike_recovery", onset
            # unconfirmed candidate: fall through to rise/step, then C
    kr = best_rise[1]
    rise_ok = False
    if kr >= 0 and best_rise[0] < RISE_BEATS * best_step[0]:
        lp = line_params(s1, st, stt, sty, kr, m)
        if lp is not None:
            sl, ic = lp
            rise_end = (ic + sl * (tc[-1] - tc[0])) - pre_med
            rres_r = mad_sigma(
                [yc[i] - (pre_med if i < kr else
                          ic + sl * (tc[i] - tc[0])) for i in range(m)],
                0.0)
            rise_ok = (rise_end >= max(EFFECT_MIN, 1.5 * rres_r)
                       and med(yc[kr:]) - pre_med >= max(EFFECT_MIN,
                                                         1.5 * rres_r)
                       and (flat - best_rise[0]) / flat >= IMP_MIN)

    def split_onset(k):
        return (tc[k - 1] + tc[k]) / 2.0

    def late_k(kind, best):
        """Latest split within LATE_FRAC of the best SSE, near the best."""
        lim = best[0] * (1.0 + LATE_FRAC)
        out = best[1]
        for k in range(max(6, best[1] - LATE_WIN),
                       min(m - 6, best[1] + LATE_WIN) + 1):
            if not valid(k):
                continue
            if kind == "step":
                ss = sse_const(s1, s2, 0, k) + sse_const(s1, s2, k, m)
            else:
                ss = (sse_const(s1, s2, 0, k)
                      + sse_line(s1, s2, st, stt, sty, k, m))
            if ss <= lim:
                out = k
        return out

    if rise_ok:
        rc = rm_crossing(tc, rm1, min(base, pre_med) + delta_hi)
        if rc is not None:
            onset = min(rc, split_onset(late_k("rise", best_rise)))
        else:
            onset = med([split_onset(kr),
                         split_onset(late_k("rise", best_rise))])
        if confirmed(ta, onset):
            return "sustained_rise", onset
        # unconfirmed candidate: fall through to step, then C
    if step_ok:
        cands = [split_onset(ks), split_onset(late_k("step", best_step))]
        rc = rm_crossing(tc, rm,
                         pre_med + max(0.25 * step_d, 0.5 * delta_lo))
        if rc is not None:
            cands.append(rc)
        onset = min(cands)
        if confirmed(ta, onset):
            return "step_stable", onset
        # unconfirmed candidate: fall through to C
    if tail_rule_c(ta, tc, yc, gl, pre_med, delta_lo):
        return "insufficient_data", None
    return "no_change", None


def run_one(path):
    with open(path, "r", encoding="utf-8") as fh:
        line = fh.readline()
        if not line.strip():
            fh.seek(0)
            line = fh.read()
    d = json.loads(line)
    t = [float(x) for x in d["timestamps"]]
    v = [float(x) for x in d["values"]]
    if len(t) < 4 or len(t) != len(v):
        return {"label": "insufficient_data", "onset_time": None}
    label, onset = classify(t, v)
    if onset is not None:
        onset = round(min(max(onset, t[0]), t[-1]), 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            res = run_one(os.path.join(in_dir, name))
        except Exception:
            res = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()

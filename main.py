"""Vibration trend classification and onset estimation.

Reads each JSON case (timestamps in elapsed days, positive amplitudes)
from MAKEFUN_INPUT_DIR and writes {"label", "onset_time"} to the matching
file in MAKEFUN_OUTPUT_DIR. Pure standard library, deterministic.
"""

import json
import math
import os


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_scale(vals, center):
    if not vals:
        return 0.05
    return max(1.4826 * median([abs(v - center) for v in vals]), 1e-4)


def diff_scale(y):
    if len(y) < 3:
        return 0.05
    d = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    return max(1.4826 * median(d) / math.sqrt(2.0), 1e-4)


def floor_mask(t, y):
    """Mark low inactive floor readings: a low cluster split from the rest
    of the log-amplitudes by a wide gap, far below the active level."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    mask = [False] * n
    best = None
    for k in range(1, n):
        gap = sy[k] - sy[k - 1]
        if gap < 0.35:
            continue
        lo_idx = order[:k]
        hi_idx = order[k:]
        mlo = sum(sy[:k]) / k
        mhi = sum(sy[k:]) / (n - k)
        diff = mhi - mlo
        if diff < 1.3:
            continue
        lo_t = [t[i] for i in lo_idx]
        hi_t = [t[i] for i in hi_idx]
        lo_span = max(lo_t) - min(lo_t)
        interleaved = max(lo_t) > min(hi_t) and min(lo_t) < max(hi_t)
        hi_span = max(hi_t) - min(hi_t)
        lo_density = k / max(lo_span, 1.0)
        hi_density = (n - k) / max(hi_span, 1.0)
        density_ratio = hi_density / max(lo_density, 1e-9)
        if interleaved or k < 15 or lo_span < 14.0 or diff >= 2.6 or density_ratio >= 5.0:
            if best is None or gap > best[0]:
                best = (gap, lo_idx)
    if best is not None:
        for i in best[1]:
            mask[i] = True
    return mask


def inactive_runs(t, low):
    """Indices in sustained low runs (inactive periods). Isolated low
    readings are glitches during active periods, not inactive time."""
    bad = set()
    n = len(t)
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and low[j + 1]:
            j += 1
        span = t[j] - t[i]
        if span >= 2.0 or (j - i + 1) >= 3:
            for q in range(i, j + 1):
                bad.add(q)
        i = j + 1
    return bad


def drop_glitches(y):
    """Drop isolated wild readings; sustained segments survive because the
    rolling median follows them."""
    n = len(y)
    if n < 5:
        return [True] * n
    resid = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        resid.append(y[i] - median(y[lo:hi]))
    s = mad_scale(resid, 0.0)
    thr = max(0.6, 10.0 * s)
    return [abs(r) <= thr for r in resid]


def huber(r, h):
    a = abs(r)
    if a <= h:
        return r * r
    return 2.0 * h * a - h * h


def segment_tables(by, bw, h):
    """Weighted medians and Huber costs for every bin interval [i, j)."""
    B = len(by)
    med = [[0.0] * (B + 1) for _ in range(B)]
    cost = [[0.0] * (B + 1) for _ in range(B)]
    for i in range(B):
        pairs = []
        for j in range(i + 1, B + 1):
            pairs.append((by[j - 1], bw[j - 1]))
            pairs.sort()
            total = sum(w for _, w in pairs)
            acc = 0.0
            m = pairs[-1][0]
            for val, w in pairs:
                acc += w
                if acc >= 0.5 * total:
                    m = val
                    break
            med[i][j] = m
            cost[i][j] = sum(w * huber(val - m, h) for val, w in pairs)
    return med, cost


def rise_fit(xs, ys, ws, x0, pm):
    """Fit pm + b*u + c*u^2 (u scaled to [0, 1]) by weighted least squares.
    Returns (b, c, scale) or None when the end is not rising."""
    if len(xs) < 3:
        return None
    scale = max(xs[-1] - x0, 1e-9)
    s11 = s12 = s22 = r1 = r2 = 0.0
    for x, v, w in zip(xs, ys, ws):
        u = (x - x0) / scale
        d = v - pm
        s11 += w * u * u
        s12 += w * u * u * u
        s22 += w * u * u * u * u
        r1 += w * u * d
        r2 += w * u * u * d
    det = s11 * s22 - s12 * s12
    if det <= 0:
        return None
    b = (r1 * s22 - r2 * s12) / det
    c = (s11 * r2 - s12 * r1) / det
    if b + 2.0 * c <= 0 or b + c <= 0.12:
        return None
    return b, c, scale


def linear_cost(bt, by, bw, k, h, pm, x0):
    """Cost of a continuous rising curve from the pre level at x0."""
    xs = bt[k:]
    ys = by[k:]
    ws = bw[k:]
    fit = rise_fit(xs, ys, ws, x0, pm)
    if fit is None:
        return float("inf"), 0.0
    b, c, scale = fit
    cost = 0.0
    for x, v, w in zip(xs, ys, ws):
        u = (x - x0) / scale
        cost += w * huber(v - (pm + b * u + c * u * u), h)
    return cost, (b + 2.0 * c) / scale


def refine_onset(ft, fy, split_time, h, mode, end_time=None):
    """Pick the raw split index near split_time minimizing the model cost,
    then walk back to where the departure first shows."""
    n = len(ft)
    reach = 8.0 if mode == "rise" else 6.0
    cand = [i for i in range(1, n) if abs(ft[i] - split_time) <= reach]
    if not cand:
        cand = [min(range(1, n), key=lambda i: abs(ft[i] - split_time))]
    if len(cand) > 80:
        stride = len(cand) // 80 + 1
        cand = cand[::stride]
    scored = []
    for i in cand:
        pre = fy[max(0, i - 3000):i]
        pm = median(pre)
        if mode == "rise":
            post_t = ft[i:]
            post_y = fy[i:]
            c_pre = sum(huber(v - pm, h) for v in pre)
            fit = rise_fit(post_t, post_y, [1.0] * len(post_t), ft[i], pm)
            if fit is None:
                continue
            b, cq, scale = fit
            c = c_pre + sum(
                huber(v - (pm + b * ((x - ft[i]) / scale) + cq * ((x - ft[i]) / scale) ** 2), h)
                for x, v in zip(post_t, post_y)
            )
        else:
            stop = n if end_time is None else max(i + 1, sum(1 for x in ft if x < end_time))
            post = fy[i:stop]
            if not post:
                continue
            qm = median(post)
            c = sum(huber(v - pm, h) for v in pre) + sum(huber(v - qm, h) for v in post)
        scored.append((c, i))
    if not scored:
        return split_time
    min_c = min(c for c, _ in scored)
    if mode == "rise":
        # The cost stays flat while baseline wiggle can still be absorbed
        # into the rising curve; the onset is the last split that still
        # fits nearly as well.
        i = max(i for c, i in scored if c <= 1.10 * min_c)
    else:
        i = min(scored)[1]
    pre_med = median(fy[:i])
    stop = n if end_time is None else max(i + 1, sum(1 for x in ft if x < end_time))
    post_med = median(fy[i:stop]) if stop > i else pre_med
    delta = post_med - pre_med
    if delta > 0 and mode != "rise":
        while i >= 3 and median(fy[i - 3:i]) > pre_med + 0.35 * delta:
            i -= 1
    if i <= 0:
        return ft[0]
    return 0.5 * (ft[i - 1] + ft[i])


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log(x) if x > 0 else math.log(1e-12) for x in v]
    low = floor_mask(t, y)
    inactive = inactive_runs(t, low)
    active_ts = [t[i] for i in range(n) if i not in inactive]
    if len(active_ts) < 15:
        return "insufficient_data", None
    if active_ts[-1] - active_ts[0] < 14.0:
        return "insufficient_data", None

    keep_idx = [i for i in range(n) if not low[i]]
    ky = [y[i] for i in keep_idx]
    keep = drop_glitches(ky)
    ft = [t[keep_idx[i]] for i in range(len(keep_idx)) if keep[i]]
    fy = [ky[i] for i in range(len(keep_idx)) if keep[i]]
    if len(ft) < 10:
        return "insufficient_data", None

    s = diff_scale(fy)
    h = max(0.08, 2.0 * s)
    span = ft[-1] - ft[0]

    # Bin the active series for the segmented search.
    width = max(span / 120.0, 0.25)
    bins = {}
    for tt, vv in zip(ft, fy):
        b = int((tt - ft[0]) / width)
        bins.setdefault(b, []).append((tt, vv))
    keys = sorted(bins)
    bt = []
    by = []
    bw = []
    bstart = []
    bmin = []
    bmax = []
    for b in keys:
        pts = bins[b]
        bt.append(median([p[0] for p in pts]))
        by.append(median([p[1] for p in pts]))
        bw.append(float(len(pts)))
        bstart.append(ft[0] + b * width)
        bmin.append(min(p[0] for p in pts))
        bmax.append(max(p[0] for p in pts))
    B = len(bt)
    med, cost = segment_tables(by, bw, h)
    flat_cost = cost[0][B]
    cum = [0.0]
    for w in bw:
        cum.append(cum[-1] + w)

    def raw_bounds(k):
        """Raw pre/post counts and spans for a bin split k."""
        npc = int(cum[k])
        nqc = int(cum[B] - cum[k])
        pre_span = (bmax[k - 1] - ft[0]) if k >= 1 and npc >= 2 else 0.0
        post_span = (ft[-1] - bmin[k]) if k < B and nqc >= 2 else 0.0
        return npc, pre_span, nqc, post_span

    def confirmed(k):
        npc, nps, nqc, nqs = raw_bounds(k)
        return npc >= 6 and nps >= 10.0 and nqc >= 7 and nqs >= 14.0

    best_step = None
    best_rise = None
    for k in range(1, B):
        if not confirmed(k):
            continue
        c_step = cost[0][k] + cost[k][B]
        if best_step is None or c_step < best_step[0]:
            best_step = (c_step, k)
        c_lin, slope = linear_cost(bt, by, bw, k, h, med[0][k], bstart[k])
        c_rise = cost[0][k] + c_lin
        if best_rise is None or c_rise < best_rise[0]:
            best_rise = (c_rise, k, slope)

    best_spike = None
    for k1 in range(1, B):
        if not confirmed(k1):
            continue
        for k2 in range(k1 + 1, B):
            mid_n = cum[k2] - cum[k1]
            fin_n = cum[B] - cum[k2]
            if mid_n < 3 or fin_n < 3:
                continue
            c = cost[0][k1] + cost[k1][k2] + cost[k2][B]
            if best_spike is None or c < best_spike[0]:
                best_spike = (c, k1, k2)

    def sig(delta, npc, nqc):
        return delta > max(0.12, 4.5 * s * math.sqrt(1.0 / max(npc, 1) + 1.0 / max(nqc, 1)))

    spike_ok = False
    if best_spike is not None:
        c_sp, k1, k2 = best_spike
        elev = med[k1][k2] - med[0][k1]
        resid = med[k2][B] - med[0][k1]
        npc, _, nqc, _ = raw_bounds(k1)
        if elev > 0.18 and sig(elev, npc, nqc) and resid < 0.65 * elev and elev - resid > 0.15:
            if best_step is None or c_sp < 0.95 * best_step[0]:
                spike_ok = True

    rise_ok = False
    if best_rise is not None and best_step is not None:
        c_ri, k_r, slope = best_rise
        k = k_r
        post_bins = by[k:]
        if len(post_bins) >= 4 and slope > 0:
            m = max(1, len(post_bins) // 5)
            climb = median(post_bins[-m:]) - median(post_bins[:m])
            npc, _, nqc, _ = raw_bounds(k)
            total = med[k][B] - med[0][k]
            if climb > 0.15 and sig(total, npc, nqc) and c_ri < 0.93 * best_step[0]:
                rise_ok = True

    if spike_ok and (not rise_ok or best_spike[0] <= best_rise[0]):
        k1 = best_spike[1]
        k2 = best_spike[2]
        onset = refine_onset(ft, fy, bstart[k1], h, "step", end_time=bstart[k2])
        return "spike_recovery", onset
    if rise_ok:
        onset = refine_onset(ft, fy, bstart[best_rise[1]], h, "rise")
        return "sustained_rise", onset
    if best_step is not None:
        c_st, k = best_step
        delta = med[k][B] - med[0][k]
        npc, _, nqc, _ = raw_bounds(k)
        if sig(delta, npc, nqc) and c_st < 0.98 * flat_cost:
            onset = refine_onset(ft, fy, bstart[k], h, "step")
            return "step_stable", onset

    # Rule C: a clear departure only in the last few readings.
    for m in (2, 3, 4, 5):
        if len(fy) <= m + 7:
            continue
        pre = fy[:-m]
        tail = fy[-m:]
        if ft[-m - 1] - ft[0] < 10.0:
            continue
        pm = median(pre)
        sp = mad_scale(pre, pm)
        need = max(0.18, 4.0 * sp)
        if min(tail) <= pm + need:
            continue
        if median(tail) - pm <= max(0.25, 5.0 * sp):
            continue
        first_tail = ft[-m]
        pre_active = [x for x in active_ts if x < first_tail]
        if not pre_active:
            continue
        midpoint = 0.5 * (pre_active[-1] + first_tail)
        if active_ts[-1] - midpoint >= 7.0:
            continue
        gap = first_tail - pre_active[-1]
        if gap > 7.0 and tail[-1] < tail[0] - 0.15 and tail[-1] < pm + 0.5 * (median(tail) - pm):
            continue
        earlier_high = max(median(pre[i:i + 4]) for i in range(len(pre) - 3))
        if median(tail) <= earlier_high + 0.08:
            continue
        return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            case = json.load(fh)
        t = [float(x) for x in case["timestamps"]]
        v = [float(x) for x in case["values"]]
        label, onset = classify(t, v)
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
            onset = round(float(onset), 4)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()

"""Shared, dependency-free tools for FFmpeg crop tracks."""


def _simplify_track_to_budget(offsets: list, budget: int, tolerance: float = 0.0) -> list:
    """Keep at most ``budget`` knots of a linearly-interpolated track, always
    choosing the knot whose absence would move the path the most.

    Replaces evenly-spaced index sampling, which is blind to what it drops:
    it could keep one half of a 1 ms cut pair and discard the other, or skip
    the end of a hold, smearing an instant cut into a multi-second ramp.
    Splitting on the largest deviation first keeps cuts and hold ends (the
    biggest deviations there are) and spends the rest of the budget where the
    path actually curves. Returns the input unchanged when it already fits.
    """
    n = len(offsets)
    if n < 3 or (n <= budget and not tolerance) or budget < 2:
        return offsets
    import heapq

    def _worst(a: int, b: int):
        ta, va = offsets[a]
        tb, vb = offsets[b]
        span = (tb - ta) or 1e-9
        worst, worst_i = 0.0, -1
        for i in range(a + 1, b):
            t, v = offsets[i]
            err = abs(v - (va + (vb - va) * (t - ta) / span))
            if err > worst:
                worst, worst_i = err, i
        return worst, worst_i

    keep = {0, n - 1}
    heap: list = []
    w, wi = _worst(0, n - 1)
    if wi >= 0:
        heapq.heappush(heap, (-w, 0, n - 1, wi))
    while heap and len(keep) < budget:
        _neg, a, b, wi = heapq.heappop(heap)
        if -_neg <= tolerance:
            break
        keep.add(wi)
        for lo, hi in ((a, wi), (wi, b)):
            w, i = _worst(lo, hi)
            if i >= 0:
                heapq.heappush(heap, (-w, lo, hi, i))
    return [offsets[i] for i in sorted(keep)]


def linear_crop_expr(points: list, budget: int = 400) -> str:
    """Bound nesting by splitting at the median time, preserving cut pairs."""
    # Elide straight runs whose maximum deviation is within pixel rounding.
    pts = _simplify_track_to_budget(points, budget, tolerance=0.99)

    def build(lo, hi):
        if lo == hi:
            return str(pts[hi][1])
        if lo + 1 == hi:
            t0, x0 = pts[lo]
            t1, x1 = pts[hi]
            dt = t1 - t0
            if x0 == x1:
                return str(x0)
            if dt < 0.0005:
                return f"if(lt(t\\,{t1:.3f})\\,{x0}\\,{x1})"
            return f"{x0}+{x1-x0}*clip((t-{t0:.3f})/{dt:.3f}\\,0\\,1)"
        mid = (lo + hi) // 2
        return (f"if(lt(t\\,{pts[mid][0]:.3f})\\,"
                f"{build(lo, mid)}\\,{build(mid, hi)})")

    expr = build(0, len(pts) - 1)
    if budget > 80 and (len(expr) >= 59950 or expr.count("if(") >= 400):
        return linear_crop_expr(points, 80)
    return expr

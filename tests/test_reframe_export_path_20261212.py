"""The exported crop must follow the planned camera path.

``_build_crop_x_expr`` turns the reframer's keyframes into the ffmpeg ``x``
expression for the 9:16 crop. Two defects made the export diverge from the
preview:

  * consecutive equal knots were collapsed to the FIRST of each run even when
    the track is interpolated, which deletes the knot that marks the END of a
    hold — so "hold, then cut" rendered as a slide spanning the whole hold and
    "hold, then pan" started moving at the beginning of the hold;
  * tracks over the 80-knot depth limit were thinned by evenly-spaced index,
    which can drop one half of a 1 ms cut pair.

These tests evaluate the generated expression numerically (a small stand-in
for ffmpeg's expression evaluator), so they need no ffmpeg binary.
"""

import math
import re
import shutil
import subprocess
from functools import lru_cache

import pytest

from backend.services.clip_exporter import (
    _build_crop_x_expr,
    _collapse_runs_keep_ends,
    _insert_snap_transitions,
    _simplify_track_to_budget,
    _verify_face_centering,
)

SRC_W, CROP_W = 1920, 608
MAX_OFF = SRC_W - CROP_W


@lru_cache(maxsize=32)
def _compile_expr(expr):
    py = re.sub(r"\bif\(", "_if(", expr.replace("\\,", ","))
    return compile(py, "<crop>", "eval")


def _eval(expr: str, t: float) -> float:
    """Evaluate the subset of ffmpeg expression syntax the builder emits."""
    reg = {}

    def _st(i, v):
        reg[i] = v
        return v

    py = _compile_expr(expr)
    env = {
        "t": t,
        "_if": lambda c, a, b: a if c else b,
        "lt": lambda a, b: 1.0 if a < b else 0.0,
        "clip": lambda x, lo, hi: max(lo, min(hi, x)),
        "st": _st,
        "ld": lambda i: reg[i],
        "floor": math.floor,
        "max": max,
        "in_w": SRC_W,
        "in_h": 1080,
    }
    return float(eval(py, {"__builtins__": {}}, env))  # noqa: S307 — our own string


def _off(sx: int) -> int:
    return _verify_face_centering(sx, SRC_W, CROP_W)


def _prebaked(holds):
    """A frontend-style ~10 Hz track: each ``(duration_s, x_pct)`` is held,
    and every change of position is a snap, expanded to a 1 ms pair exactly as
    clip_exporter does for ``kf['snap']``."""
    kfs, t = [], 0.0
    for dur, x in holds:
        if kfs:
            kfs.append((round(t - 0.001, 3), kfs[-1][1]))
        for i in range(int(round(dur * 10))):
            kfs.append((round(t + i * 0.1, 3), x))
        t += dur
    return kfs


# ── helpers ──────────────────────────────────────────────────────────

def test_collapse_keeps_both_ends_of_a_run():
    pts = [(0.0, 5), (1.0, 5), (2.0, 5), (3.0, 9), (4.0, 9), (5.0, 2)]
    assert _collapse_runs_keep_ends(pts) == [
        (0.0, 5), (2.0, 5), (3.0, 9), (4.0, 9), (5.0, 2)]


def test_collapse_treats_one_step_runs_as_a_quantized_ramp():
    # 30,30,30,31,31,31,32… is a slow pan rounded to whole percents, not a
    # series of holds: with a jump floor, only first-of-run knots remain.
    pts = [(0.0, 300), (0.1, 300), (0.2, 300), (0.3, 319), (0.4, 319),
           (0.5, 319), (0.6, 338), (0.7, 338)]
    assert _collapse_runs_keep_ends(pts, min_jump=28.8) == [
        (0.0, 300), (0.3, 319), (0.6, 338), (0.7, 338)]
    # …but a big move after a run is a real hold, and a 1 ms pair is a cut.
    pts = [(0.0, 300), (1.0, 300), (2.0, 300), (2.1, 900), (3.0, 900),
           (3.001, 319), (4.0, 319)]
    assert _collapse_runs_keep_ends(pts, min_jump=28.8) == [
        (0.0, 300), (2.0, 300), (2.1, 900), (3.0, 900), (3.001, 319),
        (4.0, 319)]


def test_collapse_leaves_a_track_without_runs_alone():
    pts = [(0.0, 1), (1.0, 2), (2.0, 3)]
    assert _collapse_runs_keep_ends(pts) == pts


def test_simplify_returns_input_when_it_fits():
    pts = [(float(i), i * 3) for i in range(10)]
    assert _simplify_track_to_budget(pts, 80) is pts


def test_simplify_keeps_endpoints_and_cut_pairs():
    # 400 near-collinear knots with one hard cut in the middle.
    pts = [(i * 0.1, 100 + (i % 3)) for i in range(200)]
    pts += [(19.999, pts[-1][1]), (20.0, 900)]
    pts += [(20.0 + i * 0.1, 900 + (i % 3)) for i in range(1, 200)]
    out = _simplify_track_to_budget(pts, 20)
    assert len(out) <= 20
    assert out[0] == pts[0] and out[-1] == pts[-1]
    assert (19.999, pts[199][1]) in out and (20.0, 900) in out


# ── hold → cut ───────────────────────────────────────────────────────

def test_prebaked_hold_then_snap_cut_is_instant():
    kfs = _prebaked([(6.0, 30), (4.0, 70)])
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W,
                              step_mode=False, force_linear=True)
    for t in (0.0, 1.0, 3.0, 5.0, 5.9, 5.99):
        assert _eval(expr, t) == pytest.approx(_off(30), abs=1), t
    for t in (6.0, 6.1, 8.0, 9.9):
        assert _eval(expr, t) == pytest.approx(_off(70), abs=1), t


def test_many_holds_and_cuts_stay_exact():
    holds = [(3.0, 20 + (i * 37) % 60) for i in range(30)]      # 90 s, 29 cuts
    kfs = _prebaked(holds)
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W,
                              step_mode=False, force_linear=True)
    assert expr.count("if(") <= 80
    t0 = 0.0
    for dur, x in holds:
        for frac in (0.05, 0.5, 0.95):
            t = t0 + dur * frac
            assert _eval(expr, t) == pytest.approx(_off(x), abs=1), (t, x)
        t0 += dur


def test_slow_quantized_pan_stays_smooth():
    # 3 samples per whole-percent step: a slow pan, rounded. The export must
    # ramp through it, not hold-and-hop.
    kfs = [(round(i * 0.1, 3), 30 + i // 3) for i in range(60)]
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W,
                              step_mode=False, force_linear=True)
    xs = [_eval(expr, i * 0.05) for i in range(100)]
    steps = [b - a for a, b in zip(xs, xs[1:])]
    assert all(s >= 0 for s in steps)
    # No frame-to-frame hop anywhere near a whole 19 px step.
    assert max(steps) < 8, max(steps)


# ── hold → pan (backend-derived tracks) ──────────────────────────────

def test_backend_hold_then_pan_holds_until_the_pan_starts():
    shaped = _insert_snap_transitions(
        [(0.0, 35), (10.0, 71), (14.0, 71)], jump_threshold=1)
    hold_end = shaped[1][0]
    assert shaped[1][1] == 35 and 8.0 < hold_end < 10.0
    expr = _build_crop_x_expr(shaped, MAX_OFF, SRC_W, CROP_W,
                              step_mode=False, force_linear=False)
    for t in (0.0, 2.0, 5.0, hold_end - 0.05):
        assert _eval(expr, t) == pytest.approx(_off(35), abs=1), t
    mid = _eval(expr, (hold_end + 10.0) / 2)
    assert _off(35) < mid < _off(71)
    for t in (10.0, 12.0):
        assert _eval(expr, t) == pytest.approx(_off(71), abs=1), t


# ── dense tracks over the depth limit ────────────────────────────────

def test_over_budget_track_keeps_its_cuts():
    # 60 s of continuous smooth motion (600 distinct knots) with three hard
    # cuts — far over the 80-knot limit, so the track must be thinned.
    kfs = []
    for i in range(600):
        t = round(i * 0.1, 3)
        base = 50 + 14 * math.sin(2 * math.pi * t / 17.0)
        jump = 25 if (15 <= t < 30 or 45 <= t) else 0
        x = int(round(base + jump - 12))
        if kfs and abs(x - kfs[-1][1]) > 15:
            kfs.append((round(t - 0.001, 3), kfs[-1][1]))
        kfs.append((t, x))
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W,
                              step_mode=False, force_linear=True)
    assert expr.count("if(") < 400
    assert "/0.000" not in expr
    planned = dict(kfs)
    errs = [abs(_eval(expr, t) - _off(x)) for t, x in planned.items()]
    # One percent of source width is 19 px; the thinned path stays within
    # about two steps of the plan everywhere, including across the cuts.
    assert max(errs) <= 40, max(errs)
    assert sum(errs) / len(errs) <= 8
    for cut_t in (15.0, 30.0, 45.0):
        before = _eval(expr, cut_t - 0.05)
        after = _eval(expr, cut_t)
        assert abs(after - before) > 300, (cut_t, before, after)


def test_sub_millisecond_pair_does_not_divide_by_zero():
    kfs = [(0.0, 30), (5.0, 30), (5.0003, 70), (9.0, 70)]
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W,
                              step_mode=False, force_linear=True)
    assert "/0.000" not in expr
    assert _eval(expr, 4.0) == pytest.approx(_off(30), abs=1)
    assert _eval(expr, 6.0) == pytest.approx(_off(70), abs=1)


# ── step mode is unchanged ───────────────────────────────────────────

def test_step_mode_still_holds_until_the_next_knot():
    kfs = [(0.0, 30), (2.0, 30), (5.0, 70), (7.0, 70), (10.0, 30)]
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W, step_mode=True)
    assert "clip((t-" not in expr and "st(0" not in expr
    assert _eval(expr, 4.9) == _eval(expr, 0.0)
    assert _eval(expr, 5.0) == _eval(expr, 9.9)
    assert _eval(expr, 10.0) == _eval(expr, 0.0)


# ── motivated-zoom crop ──────────────────────────────────────────────

def test_zoom_chain_splits_into_valid_filters():
    """The zoom crop's expressions are full of commas. Unescaped, ffmpeg's
    filtergraph parser cuts the chain at the first one and aborts with
    "No such filter: 'if(lt(t'" — so every export carrying a push-in failed."""
    from backend.config import settings
    from backend.services.clip_exporter import _build_filter_chain

    prev = settings.REFRAMER_MOTIVATED_ZOOM
    settings.REFRAMER_MOTIVATED_ZOOM = True
    try:
        vf, _complex, _sub = _build_filter_chain(
            "9:16", 1920, 1080, None,
            subject_keyframes=[(0.0, 40), (2.0, 55), (4.0, 60)],
            zoom_keyframes=[(0.0, 1.0), (2.0, 1.1), (4.0, 1.0)])
    finally:
        settings.REFRAMER_MOTIVATED_ZOOM = prev
    assert ":eval=frame," in vf
    # Split the way ffmpeg does: on commas that are not backslash-escaped.
    parts = re.split(r"(?<!\\),", vf)
    assert all(re.match(r"^[a-z0-9_]+(=|$)", p) for p in parts), parts


def test_zoom_centre_track_keeps_a_hard_cut():
    from backend.services.clip_exporter import build_zoom_crop_filter

    kfs = _prebaked([(31.0, 30), (29.0, 70)])            # 600 knots, one cut
    crop = build_zoom_crop_filter(
        kfs, [(0.0, 1.0), (10.0, 1.1), (20.0, 1.0), (60.0, 1.0)],
        src_w=SRC_W, src_h=1080, crop_w0=CROP_W, crop_h0=1080, y_offset0=0)
    # crop=W:H:X:Y — none of the expressions contains a colon.
    w_expr, _h_expr, x_expr, _y_expr = re.split(r"(?<!\\),", crop)[0][len("crop="):].split(":")

    def centre(t):
        return _eval(x_expr, t) + _eval(w_expr, t) / 2

    for t in (22.0, 28.0, 30.0, 30.9):                    # held to the cut
        assert centre(t) == pytest.approx(0.30 * SRC_W, abs=2), t
    for t in (31.0, 31.5, 40.0, 59.0):                    # and across it
        assert centre(t) == pytest.approx(0.70 * SRC_W, abs=2), t


def test_long_track_subpercent_precision_and_cut_boundaries():
    kfs = []
    for i in range(3001):
        t = i / 10
        x = round(50 + 12 * math.sin(t * 0.88) + (10 if int(t // 25) % 2 else -10), 1)
        if i and i % 250 == 0:
            kfs.append((t - 0.001, kfs[-1][1]))
        kfs.append((t, x))
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W, force_linear=True)
    assert expr.count("if(") < 400 and len(expr) < 60000
    assert max(abs(_eval(expr, t) - _off(x)) for t, x in kfs) <= 20


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_ffmpeg_dense_track_parses():
    kfs = [(i * 0.75, 30 if i % 2 else 70) for i in range(400)]
    expr = _build_crop_x_expr(kfs, MAX_OFF, SRC_W, CROP_W, force_linear=True)
    assert expr.count("if(") == 398
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "color=s=1920x1080:d=0.1", "-vf", f"crop=608:1080:{expr}:0",
                    "-f", "null", "-"], check=True, timeout=20)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_zoom_changes_actual_pixels_and_preserves_frames():
    from backend.services.clip_exporter import build_zoom_crop_filter

    vf = build_zoom_crop_filter([(0, 50)], [(0, 1), (1, 1.2)], 640, 360, 202, 360, 0)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=black:s=640x360:r=5:d=2,drawbox=x=300:y=140:w=40:h=80:color=white:t=fill",
        "-vf", vf, "-pix_fmt", "gray", "-f", "rawvideo", "-"], timeout=20)
    assert len(raw) == 10 * 202 * 360
    widths = []
    for i in range(10):
        row = (i * 360 + 180) * 202
        widths.append(sum(px > 128 for px in raw[row:row + 202]))
    assert widths[0] == 40
    assert 47 <= widths[5] <= 49 and widths[5:] == [widths[5]] * 5
    assert widths == sorted(widths)

"""
Targeted unit tests for helper.mirror_buffer.

Background — what's actually going on:
   The bug report (.claude/RAOETAL25_MIRROR_BUFFER_BUG.md) identifies two
   defects in `mirror_buffer`:
     (1) an off-by-one slice (`eeg[..., tmpt_length::-1]` returns
         tmpt_length+1 samples, not tmpt_length);
     (2) the right buffer is a duplicate of the left (start-mirror) rather
         than a mirror of the trailing samples;
     (3) — bonus — `coords['time']` is mutated in place on the input.

   In *this* codebase, mirror_buffer is only called for rm/ri with
   buffer_length=1000ms on a 1000ms analysis window. For every standard
   sample rate in the dataset, this means `tmpt_length == n_samples`, which
   makes both (1) and (2) DEGENERATE to the correct behavior:
     - the off-by-one slice clamps because index tmpt_length is OOR
       → length stays at n (same as fix);
     - the "wrong" right buffer (start-reversed) is identical to the
       "right" right buffer (end-reversed) because start == end == whole
       signal.

   So the tests below split into two groups:

   A.  Function-level correctness tests run on arbitrary inputs (`tmpt < n`).
       These FAIL on the buggy `main` branch (either by raising in strict
       xarray, or by producing the wrong content) and PASS on the
       `fix-mirror-buffer` branch.

   B.  Pipeline-relevance tests run with `tmpt == n` (the codebase's actual
       call pattern). These PASS on both branches — they assert that buggy
       and fixed mirror_buffer produce identical output for the parameters
       the FC pipeline actually uses, confirming the bug is inert for
       standard-sample-rate sessions.

Run from the repo root:
    pytest tests/test_mirror_buffer.py -v
"""
from __future__ import annotations

import os
import sys
from copy import deepcopy

import numpy as np
import pytest
import xarray as xr

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_DIR)

from ptsa.data.timeseries import TimeSeries  # noqa: E402

import helper  # noqa: E402


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_synthetic_ts(n_samples=250, sr=250.0, n_events=2, n_channels=2):
    """3-dim TimeSeries (event, channel, time) with sample-index data."""
    data = np.tile(
        np.arange(n_samples, dtype=float),
        (n_events, n_channels, 1),
    )
    # offset per event/channel so the test can distinguish positions
    data += np.arange(n_events)[:, None, None] * 1e5
    data += np.arange(n_channels)[None, :, None] * 1e3
    times = np.arange(n_samples) / sr
    return TimeSeries.create(
        data,
        samplerate=sr,
        coords={
            "event": np.arange(n_events),
            "channel": np.arange(n_channels),
            "time": times,
        },
        dims=("event", "channel", "time"),
    )


def _fixed_mirror_buffer(eeg, buffer_length):
    """Reference implementation of the §5 fix from the bug report.

    The pipeline's real branch is `fix-mirror-buffer`; this stand-alone
    copy lives in the test so that Group B can compare buggy vs fixed
    output on the same checkout (otherwise we'd need both branches' code
    importable at once).
    """
    sr = float(eeg.samplerate)
    tmpt_length = int(buffer_length * (1 / 1000) * sr)
    if tmpt_length <= 0:
        return eeg
    left_data = np.asarray(eeg[..., :tmpt_length].data)[..., ::-1]
    right_data = np.asarray(eeg[..., -tmpt_length:].data)[..., ::-1]
    coords_left = {k: eeg.coords[k] for k in eeg.coords if k != "time"}
    coords_right = dict(coords_left)
    coords_left["time"] = eeg.time.data[:tmpt_length][::-1]
    coords_right["time"] = eeg.time.data[-tmpt_length:][::-1]
    left = TimeSeries(data=left_data, dims=eeg.dims, coords=coords_left)
    right = TimeSeries(data=right_data, dims=eeg.dims, coords=coords_right)
    return xr.concat([left, eeg, right], dim="time")


# ──────────────────────────────────────────────────────────────────────────────
# Group A — correctness tests on arbitrary inputs (tmpt < n)
#           FAIL on buggy branch, PASS on fix branch
# ──────────────────────────────────────────────────────────────────────────────

def test_A_runs_without_error_when_tmpt_less_than_n():
    """
    Buggy code raises ValueError in strict xarray when assigning a shorter
    array to the input's time coord. A correct mirror_buffer must not raise.
    """
    ts = _make_synthetic_ts(n_samples=250, sr=250.0)
    try:
        out = helper.mirror_buffer(ts, buffer_length=100.0)
    except ValueError as e:
        pytest.fail(
            f"mirror_buffer raised ValueError on tmpt(25) < n(250): {e}. "
            "Bug §2.2 (in-place coord mutation of input) is firing."
        )
    assert out.shape[-1] > ts.shape[-1], "buffered output should be longer than input"


def test_A_length_no_off_by_one():
    """Output length must be exactly n + 2*tmpt_length."""
    n, sr = 250, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    buf_ms = 100.0
    tmpt = int(buf_ms * sr / 1000)
    try:
        out = helper.mirror_buffer(ts, buffer_length=buf_ms)
    except ValueError:
        pytest.fail("mirror_buffer raised — see test_A_runs_without_error.")
    assert out.shape[-1] == n + 2 * tmpt, (
        f"length off-by-one: got {out.shape[-1]}, expected {n + 2*tmpt}"
    )


def test_A_right_buffer_mirrors_end_of_signal():
    """Right buffer = last tmpt samples reversed (NOT a duplicate of the left)."""
    n, sr = 250, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    tmpt = 25
    try:
        out = helper.mirror_buffer(ts, buffer_length=100.0)
    except ValueError:
        pytest.fail("mirror_buffer raised — see test_A_runs_without_error.")
    arr = np.asarray(out)[0, 0]  # event 0, channel 0
    # Channel 0 / event 0 data is just np.arange(250) -> last 25 reversed = [249..225]
    expected_right = np.arange(n - 1, n - 1 - tmpt, -1, dtype=float)
    np.testing.assert_array_equal(
        arr[-tmpt:], expected_right,
        err_msg="Right buffer is not the end-of-signal mirror.",
    )


def test_A_left_buffer_mirrors_start_of_signal():
    n, sr = 250, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    tmpt = 25
    try:
        out = helper.mirror_buffer(ts, buffer_length=100.0)
    except ValueError:
        pytest.fail("mirror_buffer raised — see test_A_runs_without_error.")
    arr = np.asarray(out)[0, 0]
    expected_left = np.arange(tmpt - 1, -1, -1, dtype=float)
    np.testing.assert_array_equal(arr[:tmpt], expected_left)


def test_A_does_not_mutate_input_time_coord():
    """Buggy code mutates the input EEG's time coord in place (bug §7)."""
    n, sr = 250, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    original_time = np.asarray(ts.time.values).copy()
    try:
        _ = helper.mirror_buffer(ts, buffer_length=100.0)
    except ValueError:
        # Even when buggy code raises, it has already mutated coords
        pass
    after_time = np.asarray(ts.time.values)
    if len(after_time) != len(original_time) or not np.array_equal(after_time, original_time):
        pytest.fail(
            f"mirror_buffer mutated input ts.time coord. "
            f"before={original_time[:3]}.. len={len(original_time)}, "
            f"after={after_time[:3]}.. len={len(after_time)}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Group B — pipeline-relevance tests with tmpt == n
#           PASS on both branches; documents that the bug is inert in the
#           codebase's actual call pattern.
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("sr", [500.0, 1000.0, 250.0])
def test_B_buggy_equals_fixed_when_tmpt_equals_n(sr):
    """
    For the rm/ri call (1000ms buffer on a 1000ms analysis window),
    tmpt_length = n_samples. In that regime, both the off-by-one slice and
    the right-equals-left bug degenerate to correct output.

    A small random EEG-shaped TimeSeries demonstrates the equality directly.
    """
    n = int(sr)  # 1000ms at sr Hz
    rng = np.random.default_rng(20260517)
    data = rng.normal(size=(3, 5, n))  # 3 events, 5 channels, n time
    times = np.linspace(-1000, 0, n, endpoint=False)
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": np.arange(3), "channel": np.arange(5), "time": times},
        dims=("event", "channel", "time"),
    )
    ts_a = deepcopy(ts)
    ts_b = deepcopy(ts)
    out_buggy = helper.mirror_buffer(ts_a, 1000)  # may also work without raising
    out_fixed = _fixed_mirror_buffer(ts_b, 1000)
    assert out_buggy.shape == out_fixed.shape, (
        f"shape mismatch buggy={out_buggy.shape} fixed={out_fixed.shape}"
    )
    a = np.asarray(out_buggy.data)
    b = np.asarray(out_fixed.data)
    assert np.array_equal(a, b), (
        f"For sr={sr}, tmpt==n: buggy and fixed should produce identical "
        f"output. max|diff|={np.abs(a - b).max()}"
    )


def test_B_bug_inert_with_real_eeg_data_pattern():
    """
    Same as the parameterized test but with a higher-amplitude signal
    closer to real EEG values. PASS on both branches.
    """
    sr = 500.0
    n = int(sr)
    rng = np.random.default_rng(99)
    data = rng.normal(loc=0, scale=200, size=(10, 30, n))  # plausible EEG µV
    times = np.linspace(-1000, 0, n, endpoint=False)
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": np.arange(10), "channel": np.arange(30), "time": times},
        dims=("event", "channel", "time"),
    )
    ts_a = deepcopy(ts)
    ts_b = deepcopy(ts)
    out_buggy = helper.mirror_buffer(ts_a, 1000)
    out_fixed = _fixed_mirror_buffer(ts_b, 1000)
    a = np.asarray(out_buggy.data)
    b = np.asarray(out_fixed.data)
    assert np.array_equal(a, b)


# ──────────────────────────────────────────────────────────────────────────────
# Group C — additional correctness coverage
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("buffer_ms,sr,n", [
    (50.0, 250.0, 250),    # tmpt=12,  n=250 (much smaller buffer than signal)
    (200.0, 500.0, 500),   # tmpt=100, n=500
    (500.0, 1000.0, 1000), # tmpt=500, n=1000 (half-length buffer)
    (1000.0, 1000.0, 1000),# tmpt==n  (production call pattern)
])
def test_C_correctness_across_buffer_signal_ratios(buffer_ms, sr, n):
    """mirror_buffer should be correct for any 0 < tmpt <= n."""
    ts = _make_synthetic_ts(n_samples=n, sr=sr, n_events=2, n_channels=2)
    tmpt = int(buffer_ms * sr / 1000)
    out = helper.mirror_buffer(deepcopy(ts), buffer_length=buffer_ms)
    assert out.shape[-1] == n + 2 * tmpt, (
        f"shape mismatch for buffer={buffer_ms}ms, sr={sr}, n={n}: "
        f"got {out.shape[-1]}, expected {n + 2*tmpt}"
    )
    # Middle slice should equal original
    arr = np.asarray(out)
    np.testing.assert_array_equal(
        arr[..., tmpt:tmpt + n], np.asarray(ts.data),
        err_msg="middle of buffered signal != original",
    )


def test_C_raises_when_buffer_longer_than_signal():
    """tmpt_length > n_samples must raise — can't mirror more samples than the signal contains."""
    n, sr = 200, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    # buffer_ms such that tmpt = 250 > n = 200
    with pytest.raises(ValueError, match=r"more samples than"):
        helper.mirror_buffer(ts, buffer_length=1000)  # tmpt = 250


def test_C_time_coord_is_monotonic_and_uniformly_spaced():
    """
    The buffered series' time coord should be a regular extension of the
    input's time axis: monotonic, constant dt across both seams. Operations
    that rely on time values (resample, range-select) need this.
    """
    n, sr = 250, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    expected_dt = float(np.asarray(ts.time.data)[1] - np.asarray(ts.time.data)[0])
    out = helper.mirror_buffer(ts, buffer_length=200.0)  # tmpt=50
    time = np.asarray(out.time.data)
    diffs = np.diff(time)
    # All steps should be approximately equal to dt
    np.testing.assert_allclose(
        diffs, expected_dt, rtol=1e-9,
        err_msg=f"non-uniform time spacing across buffered signal. dt={expected_dt}, diffs={diffs[:5]}..{diffs[-5:]}",
    )
    assert np.all(diffs > 0), "time coord is not strictly monotonic"


def test_C_time_coord_seams_continue_input_time_axis():
    """
    Buffer time at the seams must be exactly one dt before/after the
    input's first/last sample — no gaps, no overlaps.
    """
    n, sr = 250, 250.0
    ts = _make_synthetic_ts(n_samples=n, sr=sr)
    in_time = np.asarray(ts.time.data)
    dt = float(in_time[1] - in_time[0])
    tmpt = 50
    out = helper.mirror_buffer(ts, buffer_length=200.0)
    out_time = np.asarray(out.time.data)
    # Sample at position tmpt-1 (just before the input begins) should be
    # exactly in_time[0] - dt; sample at position tmpt+n (just after input)
    # should be exactly in_time[-1] + dt.
    assert np.isclose(out_time[tmpt - 1], in_time[0] - dt, rtol=1e-9), (
        f"left seam time: got {out_time[tmpt - 1]}, expected {in_time[0] - dt}"
    )
    assert np.isclose(out_time[tmpt + n], in_time[-1] + dt, rtol=1e-9), (
        f"right seam time: got {out_time[tmpt + n]}, expected {in_time[-1] + dt}"
    )
    # And the input's own time range is preserved verbatim in the middle slice
    np.testing.assert_allclose(out_time[tmpt:tmpt + n], in_time, rtol=1e-12)


def test_C_left_and_right_buffers_independent():
    """
    Edit the start vs end of the input independently. The left buffer must
    track the start, the right buffer must track the end. (Catches the
    bug's right=left behavior.)
    """
    n, sr = 250, 250.0
    rng = np.random.default_rng(1)
    data = rng.normal(size=(1, 1, n))
    times = np.arange(n) / sr
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": [0], "channel": [0], "time": times},
        dims=("event", "channel", "time"),
    )
    # Modify only the start. Right buffer should be UNCHANGED.
    ts_modified_start = ts.copy(deep=True)
    ts_modified_start.data[..., :30] = 999.0
    out_orig = helper.mirror_buffer(ts.copy(deep=True), 100.0)  # tmpt=25
    out_mod = helper.mirror_buffer(ts_modified_start, 100.0)
    arr_orig = np.asarray(out_orig)[0, 0]
    arr_mod = np.asarray(out_mod)[0, 0]
    np.testing.assert_array_equal(
        arr_orig[-25:], arr_mod[-25:],
        err_msg="Modifying the START of the signal changed the RIGHT buffer "
                "— right buffer is incorrectly tracking the start (bug §2.2).",
    )
    # Now modify only the end. Left buffer should be unchanged.
    ts_modified_end = ts.copy(deep=True)
    ts_modified_end.data[..., -30:] = 999.0
    out_mod_end = helper.mirror_buffer(ts_modified_end, 100.0)
    arr_mod_end = np.asarray(out_mod_end)[0, 0]
    np.testing.assert_array_equal(
        arr_orig[:25], arr_mod_end[:25],
        err_msg="Modifying the END of the signal changed the LEFT buffer.",
    )


def test_C_middle_slice_equals_original():
    """The center of the buffered signal must be the original signal verbatim."""
    n, sr = 300, 200.0
    rng = np.random.default_rng(42)
    data = rng.normal(size=(2, 3, n))
    times = np.arange(n) / sr
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": np.arange(2), "channel": np.arange(3), "time": times},
        dims=("event", "channel", "time"),
    )
    out = helper.mirror_buffer(ts.copy(deep=True), 250.0)  # tmpt=50
    arr = np.asarray(out)
    np.testing.assert_array_equal(
        arr[..., 50:50 + n], data,
        err_msg="Center of buffered signal does not equal original input.",
    )


def test_C_continuity_at_left_seam():
    """
    At the seam between left buffer and original, the two samples on either
    side should equal each other (mirror semantics: last sample of left
    buffer = first sample of original).
    """
    n, sr = 250, 250.0
    rng = np.random.default_rng(0)
    data = rng.normal(size=(2, 2, n))
    times = np.arange(n) / sr
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": np.arange(2), "channel": np.arange(2), "time": times},
        dims=("event", "channel", "time"),
    )
    tmpt = 50
    out = helper.mirror_buffer(ts, 200.0)
    arr = np.asarray(out)
    # left buffer ends at index tmpt-1; original starts at index tmpt.
    # By mirror semantics they should be equal (both = x_1).
    np.testing.assert_array_equal(
        arr[..., tmpt - 1], arr[..., tmpt],
        err_msg="Left seam discontinuity — last left-buffer sample != first signal sample.",
    )


def test_C_continuity_at_right_seam():
    """Last sample of original = first sample of right buffer (both = x_n)."""
    n, sr = 250, 250.0
    rng = np.random.default_rng(0)
    data = rng.normal(size=(2, 2, n))
    times = np.arange(n) / sr
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": np.arange(2), "channel": np.arange(2), "time": times},
        dims=("event", "channel", "time"),
    )
    tmpt = 50
    out = helper.mirror_buffer(ts, 200.0)
    arr = np.asarray(out)
    np.testing.assert_array_equal(
        arr[..., tmpt + n - 1], arr[..., tmpt + n],
        err_msg="Right seam discontinuity — last signal sample != first right-buffer sample.",
    )


def test_C_raises_on_nonpositive_buffer_length():
    """buffer_length=0 (or negative) must raise — silently returning the
    input would corrupt downstream consumers who expect a buffered series."""
    ts = _make_synthetic_ts(n_samples=100, sr=500.0)
    with pytest.raises(ValueError):
        helper.mirror_buffer(ts, 0)
    with pytest.raises(ValueError):
        helper.mirror_buffer(ts, -100)


def test_C_real_eeg_round_trip_via_pipeline_call_pattern():
    """
    Load a small real EEG and run mirror_buffer with the production call
    pattern (buffer_length=1000 on rm window). The result should be
    finite, of the right shape, and have correct boundary properties.
    """
    pytest.importorskip("cmlreaders")
    from cmlreaders import CMLReader
    try:
        reader = CMLReader(subject="R1001P", experiment="FR1", session=0)
        events = reader.load("events")
        scheme = reader.load("pairs")
    except Exception:
        pytest.skip("real EEG not accessible from this environment")
    word_events = events[events.type == "WORD"].head(4)
    eeg = reader.load_eeg(
        events=word_events, rel_start=-1000, rel_stop=0, scheme=scheme,
    ).to_ptsa()
    if "channels" in eeg.dims:
        eeg = eeg.rename({"channels": "channel"})
    if "events" in eeg.dims:
        eeg = eeg.rename({"events": "event"})
    eeg = eeg.transpose("event", "channel", "time")
    n = eeg.shape[-1]
    sr = float(eeg.samplerate)
    tmpt = int(1000 * sr / 1000)

    out = helper.mirror_buffer(eeg, 1000)
    assert out.shape[-1] == n + 2 * tmpt
    assert np.isfinite(np.asarray(out.data)).all()
    # Boundary properties
    arr = np.asarray(out)
    orig = np.asarray(eeg.data)
    np.testing.assert_array_equal(arr[..., tmpt:tmpt + n], orig)


def test_helper_matches_fixed_reference_for_non_integer_sample_rate():
    """
    Some sessions in the dataset have non-integer sample rates (249.85,
    499.7071, ...). For those, tmpt_length != n_samples and the bug fires
    in the unfixed version. This test exercises that exact regime and
    asserts that helper.mirror_buffer agrees with the §5 reference
    implementation — i.e. correctness in the regime that exposes the bug
    on the unfixed branch.
    """
    sr = 249.85
    # n=250 disagrees with tmpt=int(1000*sr/1000)=249 → tmpt < n exercises the bug.
    n = int(sr) + 1
    rng = np.random.default_rng(2026)
    data = rng.normal(size=(2, 2, n))
    times = np.arange(n) / sr
    ts = TimeSeries.create(
        data, samplerate=sr,
        coords={"event": np.arange(2), "channel": np.arange(2), "time": times},
        dims=("event", "channel", "time"),
    )
    ts_a = deepcopy(ts)
    ts_b = deepcopy(ts)
    try:
        out_helper = helper.mirror_buffer(ts_a, 1000)
    except ValueError as e:
        pytest.fail(
            f"helper.mirror_buffer raised on tmpt!=n input: {e}. "
            "The unfixed in-place coord mutation is firing."
        )
    out_ref = _fixed_mirror_buffer(ts_b, 1000)
    a = np.asarray(out_helper.data)
    b = np.asarray(out_ref.data)
    assert a.shape == b.shape, (
        f"shape mismatch helper={a.shape} ref={b.shape}: off-by-one bug"
    )
    assert np.array_equal(a, b), (
        f"helper.mirror_buffer disagrees with the §5 fix at sr={sr}, n={n}, "
        f"tmpt={int(1000*sr/1000)}. max|diff|={np.abs(a - b).max()}"
    )

import numpy as np
import pytest
from conftest import to_np

from pymultitaper import multitaper_spectrogram, spectrogram


def nts_nwl_gen(count):
    """Generate random time step and window length values."""
    rng = np.random.default_rng(42)
    nts_values = rng.integers(10, 1000, size=count).tolist()
    nwl_values = rng.integers(10, 1000, size=count).tolist()
    params = []
    for nts, nwl in zip(nts_values, nwl_values):
        params.append(pytest.param(nts, nwl, id=f"nts_{nts}_nwl_{nwl}"))
    return params


@pytest.mark.parametrize("nts, nwl", nts_nwl_gen(10))
def test_check_nframe(sig, nts, nwl):
    """Test that frame times match expected values for various time steps."""

    data, fs, _ = sig

    ts = nts / fs
    wl = nwl / fs
    # Keep every frame starting at or before the final sample.
    starts = np.arange(-(nwl // 2), data.shape[0], nts)
    desired_times = (starts + nwl // 2) / fs
    _, times, _ = spectrogram(
        data,
        fs=fs,
        time_step=ts,
        window_length=wl,
        db_scale=False,
        boundary_pad=True,
    )

    _, times_mt, _ = multitaper_spectrogram(
        data,
        fs=fs,
        time_step=ts,
        window_length=wl,
        db_scale=False,
        boundary_pad=True,
    )

    times = to_np(times)
    times_mt = to_np(times_mt)

    assert times.shape == desired_times.shape
    assert np.allclose(times, desired_times)
    assert times_mt.shape == desired_times.shape
    assert np.allclose(times_mt, desired_times)


def test_padded_edge_impulses(xp):
    data = xp.zeros(13)
    data[0], data[-1] = 1, 2
    _, times, psd = spectrogram(
        data,
        fs=8,
        time_step=1,
        window_shape="boxcar",
        detrend="off",
        boundary_pad=True,
        db_scale=False,
    )
    # Windows start at -4, 4 and 12. Only the last one sees the final impulse.
    np.testing.assert_allclose(to_np(times), [0, 1, 2])
    np.testing.assert_allclose(to_np(psd[0]), np.array([1, 0, 4]) / 64)


def test_padded_first_frame_center(xp):
    data = xp.zeros(8)
    data[0] = 1
    _, times, psd = spectrogram(
        data,
        fs=8,
        time_step=0.25,
        window_length=0.5,
        window_shape="hann",
        detrend="off",
        boundary_pad=True,
        db_scale=False,
    )
    # The first sample falls at the peak of the periodic Hann window.
    np.testing.assert_allclose(to_np(times), [0, 0.25, 0.5, 0.75, 1])
    np.testing.assert_allclose(to_np(psd[0]), [1 / 12, 0, 0, 0, 0], atol=1e-15)

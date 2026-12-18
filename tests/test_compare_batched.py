from inspect import Parameter, signature

import pytest
from conftest import ts_wl_gen

from pymultitaper import (
    batched_multitaper_spectrogram,
    batched_spectrogram,
    multitaper_spectrogram,
    spectrogram,
)


@pytest.mark.parametrize(
    "single, batch",
    [
        (spectrogram, batched_spectrogram),
        (multitaper_spectrogram, batched_multitaper_spectrogram),
    ],
)
def test_batched_signature(single, batch):
    params = signature(batch).parameters
    positional = [
        p.name for p in params.values() if p.kind == Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert positional == [
        "signal_list",
        "fs",
        "time_step",
        "window_length",
        "mode",
        "chunk_size",
        "boundary_pad",
    ]
    for name, param in signature(single).parameters.items():
        if name != "data":
            assert params[name].default == param.default


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_zero_power_in_db(xp):
    _, _, specs = batched_spectrogram(
        [xp.zeros(8), xp.arange(16)], fs=8, time_step=1, mode="batched"
    )
    assert specs[0].shape == (5, 1)
    assert xp.isneginf(specs[0]).all()


@pytest.mark.parametrize(
    "func_pair",
    [
        (spectrogram, batched_spectrogram),
        (multitaper_spectrogram, batched_multitaper_spectrogram),
    ],
    ids=lambda v: f"{v[0].__name__}_vs_{v[1].__name__}",
)
@pytest.mark.parametrize("detrend", ["off", "constant", "linear"])
@pytest.mark.parametrize(
    "boundary_pad", [True, False], ids=lambda v: "padded" if v else ""
)
@pytest.mark.parametrize("time_step, window_length", ts_wl_gen())
@pytest.mark.parametrize(
    "mode", ["loop", "batched", "chunk_batched"], ids=lambda v: f"mode_{v}"
)
def test_compare_batched_spectrogram(
    func_pair,
    detrend,
    boundary_pad,
    time_step,
    window_length,
    mode,
    sig_list,
):
    """Test that batched_spectrogram matches individual spectrogram calls."""
    # Generate white noise signal list
    data_list, fs, xp = sig_list

    kwargs = {
        "fs": fs,
        "time_step": time_step,
        "window_length": window_length,
        "db_scale": False,
        "detrend": detrend,
        "boundary_pad": boundary_pad,
    }

    single_func, batch_func = func_pair

    b_freqs, b_time_list, b_spec_list = batch_func(
        data_list, mode=mode, chunk_size=3, **kwargs
    )

    time_list, spec_list = [], []
    for data in data_list:
        freqs, times, spec = single_func(data, **kwargs)
        time_list.append(times)
        spec_list.append(spec)

    assert len(b_time_list) == len(b_spec_list) == len(data_list)
    assert b_freqs.shape == freqs.shape
    assert xp.allclose(b_freqs, freqs)
    for t1, t2 in zip(b_time_list, time_list):
        assert t1.shape == t2.shape
        assert xp.allclose(t1, t2)
    for s1, s2 in zip(b_spec_list, spec_list):
        assert s1.shape == s2.shape
        assert xp.allclose(s1, s2)


@pytest.mark.parametrize("mode", ["batched", "chunk_batched"])
def test_mixed_dtypes_and_independent_times(xp, mode):
    signals = [xp.zeros(8, dtype=xp.int16), xp.full(10, 0.5)]
    for inputs, index in [(signals, 1), (signals[::-1], 0)]:
        _, times, specs = batched_spectrogram(
            inputs,
            8,
            1,
            mode=mode,
            chunk_size=2,
            window_shape="boxcar",
            detrend="off",
            db_scale=False,
        )
        assert specs[index][0, 0].item() == pytest.approx(0.25)
        times[0][0] = -1
        assert times[1][0].item() == 0.5


@pytest.mark.parametrize("mode", ["loop", "batched", "chunk_batched"])
def test_short_signal_in_batch(xp, mode):
    signals = [xp.ones(2), xp.ones(16)]
    kwargs = {"fs": 8, "time_step": 0.25, "window_length": 1, "db_scale": False}
    with pytest.raises(ValueError):
        batched_spectrogram(signals, mode=mode, chunk_size=2, **kwargs)

    _, times, specs = batched_spectrogram(
        signals, mode=mode, chunk_size=2, boundary_pad=True, **kwargs
    )
    _, t, psd = spectrogram(signals[0], boundary_pad=True, **kwargs)
    xp.testing.assert_allclose(times[0], t)
    xp.testing.assert_allclose(specs[0], psd)


@pytest.mark.parametrize("mode", ["auto", "chunk_batched"])
def test_small_batch_default_chunk_size(xp, mode):
    signals = [xp.arange(24), xp.arange(12)]
    kwargs = {
        "fs": 12,
        "time_step": 1,
        "freq_range": [1, 4],
        "weight_type": "eig",
        "db_scale": False,
    }
    freqs, times, specs = batched_multitaper_spectrogram(signals, mode=mode, **kwargs)
    assert len(times) == len(specs) == len(signals)
    for i, data in enumerate(signals):
        f, t, psd = multitaper_spectrogram(data, **kwargs)
        xp.testing.assert_allclose(freqs, f)
        xp.testing.assert_allclose(times[i], t)
        xp.testing.assert_allclose(specs[i], psd)

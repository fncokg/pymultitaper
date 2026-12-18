from typing import Literal, Optional, Union

import numpy as np

from .backend import ArrayBackend
from .spectral import _sample_count, multitaper_spectrogram, spectrogram


def _batched_call(signal_list, lens, backend, func, kwargs):
    max_len = max(lens)
    dtype = backend.xp.result_type(*[signal.dtype for signal in signal_list])
    batched_array = backend.xp.zeros((len(signal_list), max_len), dtype=dtype)
    for i, (signal, length) in enumerate(zip(signal_list, lens)):
        batched_array[i, :length] = signal

    freqs, times, spec = func(
        batched_array,
        **kwargs,
    )
    return freqs, times, spec


def _batched(func):
    """Build a list processor for a single-signal spectrogram function."""

    def wrapper(
        signal_list,
        fs,
        time_step,
        window_length,
        mode,
        chunk_size,
        boundary_pad,
        **kwargs,
    ):
        backend = ArrayBackend.like(signal_list[0])
        n_signals = len(signal_list)
        kwargs.update(
            fs=fs,
            time_step=time_step,
            window_length=window_length,
            boundary_pad=boundary_pad,
        )
        if mode == "auto":
            mode = "chunk_batched" if backend.backend == "cupy" else "loop"
        if mode in ["batched", "chunk_batched"]:
            nts = _sample_count(time_step, fs)
            nwl = _sample_count(window_length, fs) if window_length is not None else nts
            lengths_offset = int(nwl / 2) + nwl - 1 if boundary_pad else 0

            def get_nframes(length):
                nframes = (length + lengths_offset - nwl + 1 + nts - 1) // nts
                if nframes <= 0:
                    raise ValueError(
                        f"Signal length {length} is too short for the given window_length {window_length} and time_step {time_step}."
                    )
                return nframes

            if mode == "batched":
                lens = [signal.shape[0] for signal in signal_list]
                freqs, times, spec = _batched_call(
                    signal_list, lens, backend, func, kwargs
                )
                spec_list = []
                time_list = []
                for i, length in enumerate(lens):
                    nframes = get_nframes(length)
                    spec_list.append(spec[i, :, :nframes])
                    time_list.append(times[:nframes].copy())
            elif mode == "chunk_batched":
                chunk_size = (
                    max(1, n_signals // 10) if chunk_size is None else chunk_size
                )
                sort_ids = np.argsort([signal.shape[0] for signal in signal_list])
                spec_list = [None] * n_signals
                time_list = [None] * n_signals
                for chunk_id in range(0, n_signals, chunk_size):
                    ids = sort_ids[chunk_id : chunk_id + chunk_size]
                    chunk = [signal_list[i] for i in ids]
                    lens = [signal.shape[0] for signal in chunk]
                    freqs, times, spec = _batched_call(
                        chunk, lens, backend, func, kwargs
                    )

                    for i, length in enumerate(lens):
                        nframes = get_nframes(length)
                        spec_list[ids[i]] = spec[i, :, :nframes]
                        time_list[ids[i]] = times[:nframes].copy()
        elif mode == "loop":
            freqs = None
            spec_list = []
            time_list = []
            for signal in signal_list:
                freqs, times, spec = func(
                    signal,
                    **kwargs,
                )
                spec_list.append(spec)
                time_list.append(times)
        else:
            raise ValueError(
                f"Invalid mode: {mode}. Expected 'auto', 'loop', 'batched' or 'chunk_batched'."
            )
        return freqs, time_list, spec_list

    return wrapper


_run_single = _batched(spectrogram)
_run_multitaper = _batched(multitaper_spectrogram)


def batched_spectrogram(
    signal_list: list,
    fs: float,
    time_step: float,
    window_length: Optional[float] = None,
    mode: Literal["auto", "loop", "batched", "chunk_batched"] = "auto",
    chunk_size: Optional[int] = None,
    boundary_pad: bool = False,
    *,
    window_shape: Union[str, tuple] = "hamming",
    freq_range: Optional[list] = None,
    detrend: Literal["constant", "linear", "off"] = "constant",
    nfft: Optional[int] = None,
    db_scale: bool = True,
    p_ref: float = 2e-5,
):
    """
    Compute spectrograms for a list of signals with selectable execution mode.

    This function accepts a list of 1D signals of varying lengths and supports
    four execution strategies through ``mode``:

    - ``"auto"``: select ``"loop"`` for NumPy or ``"chunk_batched"`` for CuPy.
    - ``"loop"``: compute each signal independently.
    - ``"batched"``: pad all signals to a common length and run one batched call.
    - ``"chunk_batched"``: split signals into chunks of similar
        lengths to reduce padding.

    Spectrogram computation is otherwise identical to
    [`spectrogram`][src.pymultitaper.spectral.spectrogram], and returned results
    correspond to each input signal's valid frames.

    The computation backend (CPU or GPU) is determined by the input array type.

    Args:
        signal_list (list): A nonempty list of 1D arrays from the same backend.
            Each signal needs at least one full window unless ``boundary_pad=True``.
        fs (float): Sampling frequency.
        time_step (float): Time step between frames in seconds.
        window_length (float, optional): Window length in seconds. If ``None``,
            defaults to ``time_step``.
        window_shape (Union[str, tuple], optional): Window function shape.
            Defaults to ``"hamming"``.
        freq_range (list, optional): Inclusive ``[fmin, fmax]`` in Hz with approximate
            endpoint comparisons. ``None`` keeps all nonnegative FFT bins.
        detrend (str, optional): Detrending method: ``"constant"``,
            ``"linear"``, or ``"off"``. Defaults to ``"constant"``.
        nfft (int, optional): Number of FFT points.
        db_scale (bool, optional): Whether to scale to dB. Defaults to
            ``True``.
        p_ref (float, optional): Reference pressure for dB conversion.
            Defaults to ``2e-5`` Pa.
        boundary_pad (bool, optional): Whether to pad data at boundaries.
            Defaults to ``False``.
        mode (Literal["auto", "loop", "batched", "chunk_batched"], optional):
            Execution mode for list processing. ``"auto"`` selects automatically
            based on backend. ``"loop"`` runs per-signal computation.
            ``"batched"`` pads all signals to a common length. ``"chunk_batched"``
            splits into chunks for memory-efficient batch processing. Defaults to ``"auto"``.
        chunk_size (int, optional): Positive number of signals per chunk when using
            ``mode="chunk_batched"``. If ``None``, defaults to ``max(1, n_signals // 10)``.

    Returns:
        freqs (NDArray): (n_freqs,) Frequency points.
        time_list (list): Independent time arrays, one per input signal.
        spec_list (list): List of PSD arrays ``(n_freqs, n_frames_i)``, one
            per input signal, with the same frames as a separate call.

    Examples:
        >>> import numpy as np
        >>> from pymultitaper import batched_spectrogram
        >>> rng = np.random.default_rng(0)
        >>> signals = [rng.standard_normal(n) for n in (100, 150)]
        >>> freqs, times, specs = batched_spectrogram(
        ...     signals, fs=1000, time_step=0.01, mode="chunk_batched", chunk_size=2
        ... )
        >>> [spec.shape for spec in specs]
        [(9, 10), (9, 15)]
    """
    return _run_single(
        signal_list,
        fs,
        time_step,
        window_length,
        mode,
        chunk_size,
        boundary_pad,
        window_shape=window_shape,
        freq_range=freq_range,
        detrend=detrend,
        nfft=nfft,
        db_scale=db_scale,
        p_ref=p_ref,
    )


def batched_multitaper_spectrogram(
    signal_list: list,
    fs: float,
    time_step: float,
    window_length: Optional[float] = None,
    mode: Literal["auto", "loop", "batched", "chunk_batched"] = "auto",
    chunk_size: Optional[int] = None,
    boundary_pad: bool = False,
    *,
    NW: float = 4.0,
    n_tapers: Optional[int] = None,
    freq_range: Optional[list] = None,
    weight_type: Literal["unity", "eig"] = "unity",
    detrend: Literal["constant", "linear", "off"] = "constant",
    nfft: Optional[int] = None,
    db_scale: bool = True,
    p_ref: float = 2e-5,
):
    """
    Compute multitaper spectrograms for a list of signals with selectable
    execution mode.

    This function accepts a list of 1D signals of varying lengths and supports
    four execution strategies through ``mode``:

    - ``"auto"``: automatically select ``"loop"`` for NumPy or ``"chunk_batched"`` for CuPy.
    - ``"loop"``: compute each signal independently.
    - ``"batched"``: pad all signals to a common length and run one batched call.
    - ``"chunk_batched"``: split signals into chunks of similar
        lengths to reduce padding.

    Spectrogram computation is otherwise identical to
    [`multitaper_spectrogram`][src.pymultitaper.spectral.multitaper_spectrogram],
    and returned results correspond to each input signal's valid frames.

    The computation backend (CPU or GPU) is determined by the input array type.

    Args:
        signal_list (list): A nonempty list of 1D arrays from the same backend.
            Each signal needs at least one full window unless ``boundary_pad=True``.
        fs (float): Sampling frequency.
        time_step (float): Time step between frames in seconds.
        window_length (float, optional): Window length in seconds. If ``None``,
            defaults to ``time_step``.
        NW (float, optional): Multitaper time-bandwidth parameter. Defaults
            to ``4.0``.
        n_tapers (int, optional): Number of tapers. If ``None``, defaults to
            ``floor(2*NW - 1)``.
        freq_range (list, optional): Inclusive ``[fmin, fmax]`` in Hz with approximate
            endpoint comparisons. ``None`` keeps all nonnegative FFT bins.
        weight_type (str, optional): Taper weighting: ``"unity"`` or ``"eig"``.
            Defaults to ``"unity"``.
        detrend (str, optional): Detrending method: ``"constant"``,
            ``"linear"``, or ``"off"``. Defaults to ``"constant"``.
        nfft (int, optional): Number of FFT points.
        db_scale (bool, optional): Whether to scale to dB. Defaults to
            ``True``.
        p_ref (float, optional): Reference pressure for dB conversion.
            Defaults to ``2e-5`` Pa.
        boundary_pad (bool, optional): Whether to pad data at boundaries.
            Defaults to ``False``.
        mode (Literal["auto", "loop", "batched", "chunk_batched"], optional):
            Execution mode for list processing. ``"auto"`` selects automatically
            based on backend. ``"loop"`` runs per-signal computation.
            ``"batched"`` pads all signals to a common length. ``"chunk_batched"``
            splits into chunks for memory-efficient batch processing. Defaults to ``"auto"``.
        chunk_size (int, optional): Positive number of signals per chunk when using
            ``mode="chunk_batched"``. If ``None``, defaults to ``max(1, n_signals // 10)``.

    Returns:
        freqs (NDArray): (n_freqs,) Frequency points.
        time_list (list): Independent time arrays, one per input signal.
        psd_list (list): List of multitaper PSD arrays ``(n_freqs, n_frames_i)``,
            one per input signal, with the same frames as a separate call.

    Examples:
        >>> import numpy as np
        >>> from pymultitaper import batched_multitaper_spectrogram
        >>> rng = np.random.default_rng(0)
        >>> signals = [rng.standard_normal(n) for n in (100, 150)]
        >>> freqs, times, specs = batched_multitaper_spectrogram(
        ...     signals, fs=1000, time_step=0.01, mode="chunk_batched", chunk_size=2
        ... )
        >>> [spec.shape for spec in specs]
        [(9, 10), (9, 15)]
    """
    return _run_multitaper(
        signal_list,
        fs,
        time_step,
        window_length,
        mode,
        chunk_size,
        boundary_pad,
        NW=NW,
        n_tapers=n_tapers,
        weight_type=weight_type,
        freq_range=freq_range,
        detrend=detrend,
        nfft=nfft,
        db_scale=db_scale,
        p_ref=p_ref,
    )

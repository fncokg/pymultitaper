<p align="center">
  <img src="https://github.com/fncokg/pymultitaper/blob/master/spectrogram.jpg?raw=true" />
</p>

# Introduction

`pymultitaper` is a fast and easy-to-use small package for multitaper spectrogram/spectrum calculation on both CPU and GPU, as well as ordinary (single-taper) spectrogram calculation.

# Installation

Install via pip:

```bash
pip install pymultitaper
```

# Usage

```python
>>> import numpy as np
>>> from pymultitaper import multitaper_spectrogram, plot_spectrogram
>>> fs = 1000
>>> data = np.random.randn(2000)
>>> freqs, times, psd = multitaper_spectrogram(
...     data, fs, time_step=0.001, window_length=0.02, NW=4
... )
>>> psd.shape
(17, 1981)
>>> fig, ax = plot_spectrogram(times, freqs, psd, cmap="viridis")
```

Multidimensional inputs are supported. The last dimension is treated as time and the output preserves the leading dimensions:

```python
>>> import numpy as np
>>> from pymultitaper import spectrogram
>>> fs = 1000
>>> data = np.random.randn(8, 2000)
>>> freqs, times, psd = spectrogram(data, fs, time_step=0.01)
>>> psd.shape  # (channels, frequencies, frames)
(8, 9, 200)
```

# GPU Support

GPU usage is automatic: **CuPy arrays in, CuPy arrays out**. Just pass a CuPy array into the spectrogram functions, and `pymultitaper` will use the GPU backend.

```python
>>> import cupy as cp
>>> from pymultitaper import multitaper_spectrogram
>>> data_gpu = cp.random.randn(2000)
>>> fs = 1000
>>> freqs, times, psd = multitaper_spectrogram(
...     data_gpu, fs, time_step=0.001, window_length=0.02, NW=4
... )
>>> psd.shape
(17, 1981)
```

**NOTE: GPU support requires `CuPy`, which is not included in the `pymultitaper` package**. For installation instructions, see the [CuPy documentation](https://docs.cupy.dev/en/stable/install.html).

# Batched Usage

When processing multiple signals (possibly of varying lengths), you can try the batched version of the spectrogram functions, which can be more efficient than processing signals one by one especially on GPU:

```python
>>> import cupy as cp
>>> from pymultitaper import batched_multitaper_spectrogram
>>> signal_list = [cp.random.randn(n) for n in (100, 150)]
>>> freqs, time_list, psd_list = batched_multitaper_spectrogram(
...     signal_list, fs=1000, time_step=0.01, mode="chunk_batched", chunk_size=2
... )
>>> [psd.shape for psd in psd_list]
[(9, 10), (9, 15)]
```

The `mode` argument controls how signals are processed.

- `auto` (default) uses `chunk_batched` on GPU and `loop` on CPU.
- `loop` processes each signal independently.
- `batched` pads all signals to a common length and processes them together.
- `chunk_batched` groups signals of similar lengths to reduce padding. The default `chunk_size` is `max(1, n_signals // 10)`.

Use a nonempty list of 1D arrays from the same backend. Each signal needs at least one full window unless `boundary_pad=True`. Each batch or chunk uses a common data type. For signals with a large DC offset and small fluctuations, convert all signals to `float64` before detrending to keep precision consistent across modes.

# Algorithm Consistency

The correctness of the algorithms is verified by automated tests:

- **`spectrogram` vs. SciPy**: Results of `pymultitaper.spectrogram` are compared against `scipy.signal.spectrogram` across various window sizes and detrending methods.
- **`multitaper_spectrogram` vs. MATLAB**: Results of `pymultitaper.multitaper_spectrogram` are validated against MATLAB's `pmtm` implementation.
- **Batch tests** compare each signal’s frequencies, frame times and power density with a separate call.

See the test code in the [tests/](https://github.com/fncokg/pymultitaper/tree/master/tests) folder, including [matlab_test.m](https://github.com/fncokg/pymultitaper/blob/master/tests/matlab_test.m) for the MATLAB reference implementation.

# Documentation

Refer to [pymultitaper documentation](https://fncokg.github.io/pymultitaper/) for more details.

# Examples

![Comparions of multitaper spectrograms](https://github.com/fncokg/pymultitaper/blob/master/spectrogram.jpg)

![Comparions of multitaper spectrums](https://github.com/fncokg/pymultitaper/blob/master/spectrum.jpg)
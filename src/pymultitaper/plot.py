import warnings
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


# A helper function to convert cupy arrays to numpy arrays for plotting
def _as_np(x):
    try:
        return x.get()
    except AttributeError:
        return x


def plot_spectrogram(
    times: NDArray,
    freqs: NDArray,
    psd: NDArray,
    ax: Optional[plt.Axes] = None,
    **kwargs: Any,
) -> tuple:
    """
    Plot the spectrogram.

    Note: Convert the spectrogram to dB scale (set `db_scale` to `True` in the spectrogram functions, or convert it manually) before plotting, otherwise the plot may not be very informative.

    Args:
        times (n_frames,): Time points of each frame
        freqs (n_freqs,): Frequency points of the spectrogram
        psd (n_freqs,n_frames): PSD spectrogram
        ax (Optional[plt.Axes], optional): The Axes object to plot the spectrogram. If `None`, a new figure will be created. Defaults to None.
        **kwargs: Additional arguments to `ax.pcolormesh`

    Returns:
        fig (plt.Figure): The figure object
        ax (plt.Axes): The Axes object

    Examples:
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt
        >>> from pymultitaper import spectrogram
        >>> freqs, times, psd = spectrogram(np.arange(32), 8, 1)
        >>> fig, ax = plot_spectrogram(times, freqs, psd, cmap="viridis")
        >>> plt.close(fig)
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    times, freqs, psd = map(_as_np, [times, freqs, psd])
    mesh = ax.pcolormesh(times, freqs, psd, **kwargs)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(mesh, ax=ax)
    return fig, ax


def plot_spectrum(
    times: NDArray,
    freqs: NDArray,
    psd: NDArray,
    time: float,
    ax: Optional[plt.Axes] = None,
    **kwargs: Any,
) -> tuple:
    """

    Plot the spectrum at the closest frame and show its actual timestamp.

    Requests outside the frame centers issue a warning and use the nearest
    endpoint.

    Args:
        times (n_frames,): Time points of each frame
        freqs (n_freqs,): Frequency points of the spectrogram
        psd (n_freqs,n_frames): PSD spectrogram
        time (float): The time point to plot the spectrum
        ax (Optional[plt.Axes], optional): The Axes object to plot the spectrum. If `None`, a new figure will be created. Defaults to None.
        **kwargs: Additional arguments to `ax.plot`

    Returns:
        fig (plt.Figure): The figure object
        ax (plt.Axes): The Axes object

    Examples:
        >>> import numpy as np
        >>> import matplotlib.pyplot as plt
        >>> from pymultitaper import spectrogram
        >>> freqs, times, psd = spectrogram(np.arange(32), 8, 1)
        >>> fig, ax = plot_spectrum(times, freqs, psd, time=0.7)
        >>> plt.close(fig)
    """
    times = np.asarray(_as_np(times))
    if not times.size or not np.isfinite(time):
        raise ValueError("time must be finite and times must be nonempty")
    idx = np.argmin(np.abs(times - time))
    if time < times.min() or time > times.max():
        warnings.warn(
            f"Requested time {time}s is outside the frame centers. "
            f"Showing the nearest frame at {times[idx]}s.",
            stacklevel=2,
        )
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    ax.plot(_as_np(freqs), _as_np(psd[:, idx]), **kwargs)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title(f"Spectrum at time {times[idx]}s")
    return fig, ax

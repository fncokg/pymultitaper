import doctest
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pymultitaper import batched, plot, spectral


@pytest.mark.parametrize("module", [spectral, batched, plot])
def test_public_examples(module):
    result = doctest.testmod(module, raise_on_error=True)
    assert result.attempted > 0


@pytest.mark.parametrize("filename", ["README.md", "mkdocs_docs/index.md"])
def test_quickstart(xp, filename):
    path = Path(__file__).resolve().parents[1] / filename
    blocks = re.findall(
        r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL
    )
    runner = doctest.DebugRunner()
    for block in blocks:
        if ("import cupy" in block) != (xp.__name__ == "cupy"):
            continue
        example = doctest.DocTestParser().get_doctest(block, {}, filename, str(path), 0)
        try:
            runner.run(example)
        finally:
            plt.close("all")
    assert runner.tries > 0


def test_plot_nearest_frame(xp):
    f, t, p = spectral.spectrogram(xp.arange(8), 8, 0.5, db_scale=False)
    with pytest.warns(UserWarning, match="outside"):
        fig, ax = plot.plot_spectrum(t, f, p, time=12)
    try:
        assert "0.75s" in ax.get_title()
        assert "12" not in ax.get_title()
        plot.plot_spectrum(t, f, p, time=0.3, ax=ax)
        assert "0.25s" in ax.get_title()
        assert np.isfinite(ax.lines[0].get_ydata()).all()
    finally:
        plt.close(fig)

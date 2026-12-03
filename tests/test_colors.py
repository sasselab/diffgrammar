"""Family colours: as many distinct colours as a figure has families, the hand-picked ten first."""
import numpy as np
from matplotlib.colors import to_rgb

from diffgrammar import plotting as P


def test_first_ten_unchanged():
    assert P.family_colors(4) == P.FAMILY_COLORS[:4]
    assert P.family_colors(60)[:10] == P.FAMILY_COLORS


def test_distinct_muted_and_stable():
    c = P.family_colors(60)
    assert len(c) == 60 and len(set(c)) == 60
    assert c == P.family_colors(60) and P.family_colors(40) == c[:40]          # same families, same colours
    lab = P._lab([to_rgb(x) for x in c])
    d = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    first = d[:10, :10].min()
    assert d.min() >= first - 1e-6                     # no closer than the closest two hand-picked colours
    extra = lab[10:]
    chroma = np.hypot(extra[:, 1], extra[:, 2])
    assert (chroma >= 22).all() and (chroma <= 65).all() and (extra[:, 0] >= 36).all() and (extra[:, 0] <= 70).all()
    grey = P._lab(to_rgb(P.SINGLE_FAMILY_C))
    assert np.linalg.norm(lab - grey, axis=1).min() > 20


def test_lab_reference_values():
    assert np.allclose(P._lab([1.0, 1.0, 1.0]), [100, 0, 0], atol=0.05)
    assert np.allclose(P._lab([1.0, 0.0, 0.0]), [53.24, 80.09, 67.20], atol=0.1)

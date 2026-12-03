"""Differences by size: B − A flipped where the sequence represses, so a repressor stronger in A never reads as B."""
import numpy as np

from diffgrammar import effects as E
from diffgrammar.seqlets import by_size


def test_repressor_stronger_in_a_points_to_a():
    a = np.array([-4.0, 1.0, -1.0, 4.0, 2.0, -0.5])
    b = np.array([-1.0, 4.0, -4.0, 1.0, -3.0, 1.5])
    got = by_size(b - a, (a + b) / 2)
    assert got[0] == -3.0                                   # B − A = +3, but A represses more: A's side
    assert np.array_equal(np.sign(got), np.sign(np.abs(b) - np.abs(a)))
    assert np.allclose(np.abs(got), np.abs(b - a))         # only the sign changes, so the seqlet cut still applies
    assert by_size(1.0, 0.0) == 1.0                         # equal sizes (A −0.5, B +0.5): plain B − A


def test_sign_is_the_larger_magnitude_for_any_pair():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 10_000))
    got = by_size(b - a, (a + b) / 2)
    assert np.array_equal(np.sign(got), np.sign(np.abs(b) - np.abs(a)))


def test_pattern_sites_read_by_size_like_seqlets(monkeypatch):
    seq = 'TTACGTTTACGTTT'                                  # ACGT at 2-6 (represses, more in A) and 8-12 (activates, more in B)
    a = np.zeros(len(seq))
    b = np.zeros(len(seq))
    a[2:6], b[2:6] = -4.0, -1.0
    a[8:12], b[8:12] = 1.0, 4.0
    mid, diff = (a + b) / 2, b - a

    def read(an, key, value):
        return {'diff': diff, 'a': a, 'b': b}[value], seq, mid
    monkeypatch.setattr(E, '_read_track', read)
    m = E.Motif('M', patterns={'p': 'ACGT'})
    sites, missing = E._pattern_sites(None, m, [('S', 'chr1:1-15')], 'diff', workers=1)
    assert not missing
    assert [round(s[0], 6) for s in sites[('S', 'chr1:1-15')]] == [-3.0, 3.0]
    sites, _ = E._pattern_sites(None, m, [('S', 'chr1:1-15')], 'a', workers=1)
    assert [s[0] for s in sites[('S', 'chr1:1-15')]] == [-4.0, 1.0]     # one condition as it stands

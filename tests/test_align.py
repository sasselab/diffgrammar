"""diffgrammar.align: motif alignment, the correlation p-value distance and cluster consensus."""
import numpy as np
import pytest

from diffgrammar import align


def _cwms(rng, n, lengths=(5, 8, 12, 16), signed=True):
    out = []
    for _ in range(n):
        L = int(rng.choice(lengths))
        m = rng.normal(size=(L, 4))
        out.append(m if signed else np.abs(m) / np.abs(m).sum(axis=1, keepdims=True))
    return out


def test_identical_matrices_are_at_distance_zero_and_offset_zero():
    rng = np.random.default_rng(0)
    cwms = _cwms(rng, 6)
    d, off, rc = align.compare(cwms, cwms, return_alignment=True)
    assert (np.diag(d) < 1e-50).all() and (np.diag(d) == d.min(axis=1)).all()
    assert (np.diag(off) == 0).all() and (np.diag(rc) == 0).all()
    assert (d > 0).all()


def test_a_shifted_copy_is_found_at_its_offset_and_a_reverse_complement_on_the_other_strand():
    rng = np.random.default_rng(1)
    m = rng.normal(size=(12, 4))
    shifted = np.vstack([rng.normal(size=(3, 4)) * 0.1, m, rng.normal(size=(2, 4)) * 0.1])     # m starts at 3
    d, off, rc = align.compare([m], [shifted], return_alignment=True)
    assert off[0, 0] == 3 and rc[0, 0] == 0 and d[0, 0] < 1e-6
    d, off, rc = align.compare([align.reverse_complement(m)], [shifted], return_alignment=True)
    assert rc[0, 0] == 1 and off[0, 0] == 3 and d[0, 0] < 1e-6
    d_fwd = align.compare([align.reverse_complement(m)], [shifted], reverse_complement=False)
    assert d_fwd[0, 0] > d[0, 0]


def test_anticorrelated_matrices_are_farther_than_unrelated_ones():
    rng = np.random.default_rng(2)
    m = rng.normal(size=(10, 4))
    d = align.compare([m, -m, rng.normal(size=(10, 4))], [m], min_overlap=10, reverse_complement=False)
    assert d[0, 0] < d[2, 0] < d[1, 0] and d[1, 0] > 1


def test_correlation_metric_is_one_minus_r():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(9, 4)), rng.normal(size=(9, 4))
    d = align.compare([a], [b], metric='correlation', min_overlap=9, reverse_complement=False)
    r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    assert np.isclose(d[0, 0], 1 - r)


def test_consensus_stacks_members_at_their_offsets():
    rng = np.random.default_rng(4)
    core = rng.normal(size=(8, 4))
    members = [core, np.vstack([np.zeros((2, 4)), core]), align.reverse_complement(np.vstack([core, np.zeros((3, 4))]))]
    d, off, rc = align.compare(members, members, return_alignment=True)
    cons = align.consensus_of_clusters(members, np.zeros(3, int), 1 - d, off, rc, norm='max', remove_low=0.0)
    assert len(cons) == 1
    c = cons[0]
    assert c.shape[1] == 4 and len(c) >= 8
    # the three copies of the core average to the core itself where they overlap
    i = next(i for i in range(len(c) - 7) if np.allclose(c[i:i + 8], core, atol=1e-9))
    assert i >= 0


def test_min_cluster_and_remove_low_trim_the_edges():
    m = np.zeros((10, 4)); m[3:7] = 1.0
    cons = align.consensus_of_clusters([m], np.zeros(1, int), np.ones((1, 1)), np.zeros((1, 1), int),
                                       np.zeros((1, 1), int), remove_low=0.075, minlen=3)
    assert len(cons[0]) == 4
    cons = align.consensus_of_clusters([m], np.zeros(1, int), np.ones((1, 1)), np.zeros((1, 1), int),
                                       np.zeros((1, 1), int), remove_low=0.075, minlen=5)
    assert not cons[0].any()


def test_gpu_and_cpu_agree():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    rng = np.random.default_rng(5)
    q, t = _cwms(rng, 20), _cwms(rng, 15)
    a = align.compare(q, t, device='cpu', return_alignment=True)
    b = align.compare(q, t, device='cuda', return_alignment=True)
    assert np.allclose(a[0], b[0], rtol=1e-9) and (a[1] == b[1]).all() and (a[2] == b[2]).all()


@pytest.mark.parametrize('signed', [True, False])
def test_matches_drg_tools_where_installed(signed):
    """The same windows, r, offsets and strands as drg_tools (zero padding, as the pipeline uses it); p-values
    within the float32 rounding of r that drg_tools kept."""
    drg = pytest.importorskip('drg_tools.motif_analysis')
    rng = np.random.default_rng(6)
    q, t = _cwms(rng, 25, signed=signed), _cwms(rng, 18, signed=signed)
    pad = 0.0
    shared = dict(min_overlap=4, reverse_complement=True, device='cpu', return_alignment=True)
    d, off, rc = align.compare(q, t, metric='correlation_pvalue', **shared)
    d_ref, off_ref, rc_ref = drg.torch_compute_similarity_motifs(
        q, t, metric='correlation_pvalue', min_sim=4, padding=pad, reverse_complement=True, device='cpu',
        return_alignment=True, exact=True, fill_logp_self=127)
    assert (off == off_ref).all() and (rc == rc_ref).all()
    assert ((d < 0.05) == (d_ref < 0.05)).all() and np.allclose(np.log10(d), np.log10(d_ref), atol=0.5)
    r = align.compare(q, t, metric='correlation', **shared)[0]
    r_ref = drg.torch_compute_similarity_motifs(q, t, metric='correlation', min_sim=4, padding=pad,
                                                reverse_complement=True, device='cpu', exact=True)
    assert np.allclose(r, r_ref, atol=1e-6)
    labels = rng.integers(0, 4, len(q))
    d_qq, off_qq, rc_qq = align.compare(q, q, **shared)
    ours = align.consensus_of_clusters(q, labels, 1 - d_qq, off_qq, rc_qq, norm='max', remove_low=0.075, minlen=3)
    theirs = drg.combine_pwms(q, labels, 1 - d_qq, off_qq, rc_qq, norm='max', remove_low=0.075, minlen=3)
    assert len(ours) == len(theirs) and all(np.allclose(a, b) for a, b in zip(ours, theirs))

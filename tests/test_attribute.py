"""The attribute step: the IG convention, its exactness across tracks, region selection, and the files it writes."""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')

from diffgrammar import attribute as A


def toy_model(n_tracks=3, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Conv1d(4, 8, 5, padding=2), torch.nn.Softplus(),
        torch.nn.Conv1d(8, n_tracks, 3, padding=1), torch.nn.AdaptiveAvgPool1d(4)).eval()


def onehot(n, L, seed=1):
    rng = np.random.default_rng(seed)
    return np.eye(4, dtype=np.float32)[rng.integers(0, 4, (n, L))].transpose(0, 2, 1)


def naive_ig(model, x, target_fn, n_steps):
    """One sequence, one step at a time: the convention spelled out."""
    alphas = np.linspace(0, 1, n_steps)
    w = np.full(n_steps, 1.0 / n_steps)
    w[0] /= 2
    w[-1] /= 2
    base = np.full_like(x, 0.25)
    acc = np.zeros_like(x, dtype=np.float64)
    for a, wk in zip(alphas, w):
        inp = torch.tensor((base + a * (x - base))[None], requires_grad=True)
        target_fn(model(inp)).sum().backward()
        acc += wk * inp.grad[0].numpy()
    return acc - acc.mean(0, keepdims=True)                       # (4, L)


def test_hypothetical_centred_and_complete():
    m, x = toy_model(), onehot(3, 40)
    t = A.Target([0], [1, 2], 'identity')
    hyp, fx, fr = A.integrated_gradients(m, x, t, n_steps=200, chunk=64)
    assert hyp.shape == (3, 2, 40, 4)
    assert np.allclose(hyp.mean(-1), 0, atol=1e-6)
    contrib = (hyp * x.transpose(0, 2, 1)[:, None]).sum(axis=(2, 3))
    ratio = contrib / (fx - fr)
    assert np.all((ratio > 0.97) & (ratio < 1.01)), ratio        # captum's weights sum to (n - 1) / n


def test_matches_naive_loop():
    m, x = toy_model(), onehot(2, 30)
    t = A.Target([1], [2], 'pow2m1', bins=(1, 3))
    hyp, _, _ = A.integrated_gradients(m, x, t, n_steps=20, chunk=7)
    for k in range(2):
        for c in range(2):
            ref = naive_ig(m, x[k], lambda y, c=c: t(y)[:, c], 20)
            assert np.allclose(hyp[k, c], ref.T, atol=1e-5)


def test_matches_captum():
    """The convention is captum's IntegratedGradients, raw gradients, trapezoid steps; then centred over bases."""
    captum = pytest.importorskip('captum.attr')
    m, x = toy_model(), onehot(2, 30)
    t = A.Target([0], [1, 2], 'sigmoid', bins=(0, 3))
    hyp, _, _ = A.integrated_gradients(m, x, t, n_steps=50, chunk=16)
    xt = torch.tensor(x)
    for c in range(2):
        ig = captum.IntegratedGradients(lambda inp, c=c: t(m(inp))[:, c], multiply_by_inputs=False)
        ref = ig.attribute(xt, baselines=torch.full_like(xt, 0.25), n_steps=50, method='riemann_trapezoid').double().numpy()
        ref = ref - ref.mean(1, keepdims=True)
        assert np.allclose(hyp[:, c], ref.transpose(0, 2, 1), atol=1e-6)


def test_predictor_object_replaces_the_factory(tmp_path):
    from diffgrammar.marginalize import TorchEnsemble
    rng = np.random.default_rng(0)
    (tmp_path / 'g.fa').write_text('>c1\n' + ''.join(rng.choice(list('ACGT'), 1500)) + '\n')
    reg = pd.DataFrame({'chrom': 'c1', 'start': [100 + 150 * k for k in range(6)]})
    reg['end'] = reg['start'] + 100
    reg.to_csv(tmp_path / 'regions.csv', index=False)
    pred = TorchEnsemble([toy_model()], ['m0'], all_tracks=['ta', 'tb', 'tc'], device='cpu')
    cfg = {'attribute': {'regions': str(tmp_path / 'regions.csv'), 'genome': str(tmp_path / 'g.fa'), 'seq_len': 64,
                         'out_dir': str(tmp_path / 'attr'), 'a': ['ta'], 'b': ['tb'], 'transform': 'identity',
                         'lfc': 0.0, 'n_steps': 8, 'check_regions': 0}}
    assert not A.finished(cfg)
    info = A.run(cfg, predictor=pred, log=lambda *a: None)
    assert info['predictor'] == 'TorchEnsemble' and info['selection']['lfc'] == 0.0
    assert A.finished(cfg) and len(list((tmp_path / 'attr').glob('*/peaks/*.npz'))) > 0


def test_condition_is_mean_of_its_tracks():
    """IG is linear in the target: a two-track condition equals the mean of its tracks attributed one at a time."""
    m, x = toy_model(), onehot(2, 30)
    both, _, _ = A.integrated_gradients(m, x, A.Target([0], [1, 2], 'identity'), n_steps=30, chunk=10)
    one, _, _ = A.integrated_gradients(m, x, A.Target([1], [2], 'identity'), n_steps=30, chunk=10)
    assert np.allclose(both[:, 1], one.mean(1), atol=1e-6)


def test_transforms():
    y = np.array([[[0.0, 1.0]]])
    assert np.allclose(A.signal(y, 'pow2m1'), [[[0.0, 1.0]]])
    assert np.allclose(A.signal(y, 'sigmoid'), 1 / (1 + np.exp(-y)))
    with pytest.raises(ValueError):
        A.Target([0], [1], 'log')


class _C:
    a, b, label_a, label_b = ['ta'], ['tb'], 'A', 'B'


def test_select_regions_measured():
    reg = pd.DataFrame({'chrom': ['c1'] * 5, 'start': range(5), 'end': range(1, 6),
                        'ta': [0.0, 4.0, 0.0, 0.0, 3.0], 'tb': [4.0, 0.0, 4.0, 0.2, 3.0]})
    pred = np.array([[0.0, 2.0],      # B, reproduced
                     [2.0, 0.0],      # A, reproduced
                     [0.0, 0.5],      # B measured, predicted too small (0.5 < 0.4 * 4)
                     [0.0, 1.0],      # measured effect too small
                     [0.0, 3.0]])     # no measured difference
    out = A.select_regions(reg, pred, _C, {'lfc': 1.0, 'min_pred_frac': 0.4})
    assert out['selected'].tolist() == [True, True, False, False, False]
    assert out.loc[[0, 1], 'class'].tolist() == ['B_high', 'A_high']
    assert (out['selection'] == 'measured').all()


def test_select_regions_predicted_only():
    reg = pd.DataFrame({'chrom': ['c1'] * 2, 'start': [0, 1], 'end': [1, 2]})
    out = A.select_regions(reg, np.array([[0.0, 5.0], [1.0, 1.2]]), _C, {'lfc': 1.0})
    assert out['selected'].tolist() == [True, False]
    assert (out['selection'] == 'predicted').all()


def test_run_writes_what_the_pipeline_reads(tmp_path):
    rng = np.random.default_rng(0)
    seq = ''.join(rng.choice(list('ACGT'), 2000))
    (tmp_path / 'g.fa').write_text('>c1\n' + seq + '\n>c2\n' + seq[::-1] + '\n')
    (tmp_path / 'factory.py').write_text(
        'import torch\n'
        'from diffgrammar.marginalize import TorchEnsemble\n'
        'def make():\n'
        '    torch.manual_seed(0)\n'
        '    m = torch.nn.Sequential(torch.nn.Conv1d(4, 3, 5, padding=2), torch.nn.AdaptiveAvgPool1d(2)).eval()\n'
        "    return TorchEnsemble([m], ['m0'], all_tracks=['ta', 'tb', 'tc'], device='cpu')\n")
    reg = pd.DataFrame({'chrom': ['c1'] * 6 + ['c2'] * 2, 'start': [100 + 150 * k for k in range(8)]})
    reg['end'] = reg['start'] + 100
    reg['ta'], reg['tb'] = 0.0, 1.0
    reg.to_csv(tmp_path / 'regions.csv', index=False)
    cfg = {'attribute': {'predictor': str(tmp_path / 'factory.py') + ':make', 'regions': str(tmp_path / 'regions.csv'),
                         'genome': str(tmp_path / 'g.fa'), 'seq_len': 64, 'out_dir': str(tmp_path / 'attr'),
                         'a': ['ta'], 'b': ['tb'], 'label_a': 'A', 'label_b': 'B', 'transform': 'identity',
                         'holdout_chroms': ['c1'], 'lfc': 0.5, 'min_pred_frac': 0.0, 'n_steps': 16, 'chunk': 8,
                         'batch_regions': 4, 'check_regions': 3}}
    cand = None
    info = A.run(cfg, log=lambda *a: None)
    cand = pd.read_csv(tmp_path / 'attr' / 'candidates.csv')
    assert set(cand['chrom']) == {'c1'}                                   # held-out chromosomes only
    kept = cand[cand['selected']]
    from diffgrammar.adapters.peak_npz import PeakNpzSource
    src = PeakNpzSource(str(tmp_path / 'attr'))
    regions = list(src.regions())
    assert len(regions) == len(kept) > 0
    r = regions[0]
    assert src.tracks == ['A', 'B'] and r.set_name in ('A_high', 'B_high')
    assert r.hypothetical['A'].shape == (64, 4) and r.onehot.shape == (64, 4)
    meta = src.metadata(src.files()[0])
    assert meta['baseline'] == 'uniform 0.25' and meta['n_steps'] == 16
    assert all(0.8 < c < 1.05 for c in meta['completeness'])
    n_files = len(src.files())
    A.run(cfg, log=lambda *a: None)                                       # resumes without rewriting
    assert len(src.files()) == n_files
    info = json.loads((tmp_path / 'attr' / 'config.json').read_text())
    assert info['conditions']['b']['tracks'] == ['tb'] and info['convergence']['against'] == 32


def test_convergence_report():
    m, x = toy_model(), onehot(4, 30)
    c = A.convergence(m, x, A.Target([0], [1], 'identity'), n_steps=64, chunk=16, batch=2)
    assert c['against'] == 128 and c['n_regions'] == 4
    assert c['relative_l1_median'] < 0.05 and c['r_median'] > 0.99           # a smooth toy model converges fast

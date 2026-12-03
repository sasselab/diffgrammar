"""
The model as the marginalization runner sees it: one-hot inputs in, per-bin tracks out.

    predict(x)   (N, 4, L) float32  ->  (n_members, N, n_tracks, n_bins) in the model's output space

A model with one value per track, (N, n_tracks), gets a bin axis of length 1.

`members` are independent models whose predictions are kept separately and averaged at read
time: held-out fold models, or replicates. Projects provide a factory function that builds the
predictor, named in the run config as 'path/to/file.py:function' or 'package.module:function', so
the package never imports a project's model code. From Python, the predictor object itself can be
passed instead.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np


class TorchEnsemble:
    """Wraps torch modules that map (N, 4, L) to (N, all_tracks, n_bins)."""

    def __init__(self, models: Sequence, member_names: Sequence[str], all_tracks: Sequence[str],
                 tracks: Optional[Sequence[str]] = None, batch_size: int = 256, device: Optional[str] = None,
                 transform: Optional[Callable] = None):
        import torch
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.models = [m.to(self.device).eval() for m in models]
        self.members = list(member_names)
        self.tracks = list(tracks or all_tracks)
        self.idx = [list(all_tracks).index(t) for t in self.tracks]
        self.batch_size = batch_size
        self.transform = transform          # applied to the raw model output, e.g. to select heads

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = None
        for b0 in range(0, len(x), self.batch_size):
            xg = self.torch.from_numpy(np.ascontiguousarray(x[b0:b0 + self.batch_size], np.float32)).to(self.device)
            with self.torch.no_grad():
                for k, m in enumerate(self.models):
                    y = m(xg)
                    if self.transform is not None:
                        y = self.transform(y)
                    y = y.float().cpu().numpy()[:, self.idx]
                    if y.ndim == 2:
                        y = y[..., None]
                    if out is None:
                        out = np.zeros((len(self.models), len(x)) + y.shape[1:], np.float32)
                    out[k, b0:b0 + len(y)] = y
        return out


def load_predictor(spec: str, **kwargs):
    """
    The project's predictor factory called with kwargs: 'path/to/file.py:function', or 'package.module:function'
    for a factory in an installed package.
    """
    path, func = spec.rsplit(':', 1)
    if not path.endswith('.py'):
        return getattr(importlib.import_module(path), func)(**kwargs)
    mod_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, func)(**kwargs)


def grelu_zoo(project: str, model_name: str = 'model', tracks: Optional[Sequence[str]] = None, batch_size: int = 512,
              device: Optional[str] = None, cache_dir: Optional[str] = None) -> TorchEnsemble:
    """
    A trained model of the gReLU model zoo as a predictor, its tracks named by its tasks. Needs grelu, imported here
    only, so diffgrammar itself does not depend on it. In a config:

        predictor = "diffgrammar.marginalize.predictor:grelu_zoo"
        predictor_kwargs = { project = "binary_atac_cell_lines" }

    The checkpoint is downloaded once into cache_dir (default $DIFFGRAMMAR_ZOO_CACHE or ~/.cache/diffgrammar/grelu-zoo)
    and loaded with gReLU's own LightningModel.load_from_checkpoint. Checkpoints written by older gReLU versions keep
    data_params inside hyper_parameters and have no performance entry, which that loader requires since gReLU 1.0
    (KeyError 'data_params'); torch >= 2.6 also refuses some of their pickled fields under weights_only. Those are
    built from their stored hyper_parameters and given their trained weights instead: the same model, unchanged.
    """
    import os
    import pickle

    import torch
    import grelu.lightning as gl
    import grelu.resources as r

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    root = Path(cache_dir or os.environ.get('DIFFGRAMMAR_ZOO_CACHE') or Path.home() / '.cache/diffgrammar/grelu-zoo') / project
    root.mkdir(parents=True, exist_ok=True)
    ckpt = Path(r.get_artifact(model_name, project=project).download(root=str(root))) / 'model.ckpt'
    try:
        lm = gl.LightningModel.load_from_checkpoint(ckpt, map_location='cpu')
    except (KeyError, pickle.UnpicklingError):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        hp = ck['hyper_parameters']
        lm = gl.LightningModel(model_params=dict(hp['model_params']), train_params=dict(hp.get('train_params', {})))
        lm.load_state_dict(ck['state_dict'])
        lm.data_params = ck.get('data_params') or hp.get('data_params') or {}
    tasks = (lm.data_params or {}).get('tasks') or {}
    names = tasks.get('name') if isinstance(tasks, dict) else None
    all_tracks = list(names) if names is not None else [f'task{i}' for i in range(lm.model_params['n_tasks'])]
    return TorchEnsemble([lm.model.eval()], member_names=[f'{project}/{model_name}'], all_tracks=all_tracks,
                         tracks=tracks, batch_size=batch_size, device=device)

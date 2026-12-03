"""
Adapters read stored attributions and yield `RegionAttributions`.

Every adapter takes its settings from the `[attributions]` table of a run config and exposes
    tracks       : the track names it can deliver
    regions()    : an iterator of RegionAttributions
`diffgrammar attribute` writes the `peak_npz` layout; attributions computed elsewhere can be saved in it, or
read by a new adapter. Everything downstream is shared.
"""
from .peak_npz import PeakNpzSource

ADAPTERS = {
    'peak_npz': PeakNpzSource,     # one file per peak, (K, L, 4) over K tracks with metadata
}


def make_source(cfg: dict):
    kind = cfg.get('adapter')
    if kind not in ADAPTERS:
        raise ValueError(f'unknown adapter {kind!r}; available: {sorted(ADAPTERS)}')
    return ADAPTERS[kind](**{k: v for k, v in cfg.items() if k != 'adapter'})

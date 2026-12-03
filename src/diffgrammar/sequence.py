"""DNA one-hot helpers. Column / channel order A, C, G, T; unknown bases (N, ...) are all zeros."""
import numpy as np

_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


def one_hot(seq: str) -> np.ndarray:
    """(L, 4) float32."""
    out = np.zeros((len(seq), 4), np.float32)
    for i, b in enumerate(seq.upper()):
        j = _IDX.get(b)
        if j is not None:
            out[i, j] = 1.0
    return out


def decode(onehot: np.ndarray) -> str:
    """(L, 4) or (4, L) one-hot to a string; all-zero positions become N."""
    x = onehot if onehot.shape[-1] == 4 else onehot.T
    s = np.array(list('ACGT'))[x.argmax(-1)]
    s[x.sum(-1) == 0] = 'N'
    return ''.join(s)

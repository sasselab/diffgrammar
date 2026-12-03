"""diffgrammar: differential motif grammar from sequence-to-function models."""
__version__ = '0.1.0'

from .contrast import Contrast, RegionAttributions, contrast_record, iter_records
from .seqlets import SeqletCollection, collect_seqlets, apply_polarity
from .analysis import Analysis, Example

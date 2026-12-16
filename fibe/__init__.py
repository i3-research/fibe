"""FIBE: Forward Inclusion Backward Elimination feature selection with stability-rank voting.

    from fibe import fibe, curate, pool_runs

    cur = curate(raw_features, drop_features=['studyID'])          # optional: code and screen a raw table
    res = fibe(cur.data, outcome, task_type='classification', model_name='consensus', random_seed=1)
    res.features, res.ranking, res.topk, res.performance
"""
from ._version import __version__
from .core import FibeResult, fibe, load_run
from .model import FibeModel, load_model
from .curation import CurationResult, apply_drop_rules, curate
from .pooling import PooledResult, pool_runs
from .preprocessing import FoldPreprocessor
from .voting import legacy_weighted_vote, stability_rank

__all__ = ['fibe', 'FibeResult', 'load_run', 'curate', 'CurationResult', 'apply_drop_rules', 'pool_runs',
           'PooledResult', 'FibeModel', 'load_model', 'FoldPreprocessor', 'stability_rank', 'legacy_weighted_vote', '__version__']

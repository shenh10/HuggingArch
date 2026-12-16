"""Round-tripping the deployment's enum-valued knobs."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.arch.layout.parallel_config import (
    CpScheme, DsaIndexerCache, ParallelConfig)


def test_request_strings_normalize_both_enum_knobs():
    # A request carries every knob as a string; one valid enum must not
    # let normalization of the other stop early.
    config = ParallelConfig.from_dict({
        "cp_scheme": "pcp",
        "dsa_indexer_cache": "replicated",
    })
    assert config.cp_scheme == CpScheme.PCP
    assert config.dsa_indexer_cache == DsaIndexerCache.REPLICATED
    assert config.validate() == []
    assert config.to_dict() == {
        **ParallelConfig().to_dict(),
        "dsa_indexer_cache": "replicated",
    }


def test_a_bad_placement_stays_a_named_validation_error():
    config = ParallelConfig.from_dict({
        "dsa_indexer_cache": "global",
    })
    assert config.validate() == [
        "dsa_indexer_cache must be one of 'sharded', 'replicated', got "
        "'global'",
    ]


def test_round_trip_keeps_the_placement():
    config = ParallelConfig(dsa_indexer_cache=DsaIndexerCache.REPLICATED)
    assert ParallelConfig.from_dict(
        config.to_dict()).dsa_indexer_cache == DsaIndexerCache.REPLICATED

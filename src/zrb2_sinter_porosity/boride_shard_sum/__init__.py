"""Fixed-point 10^10 scaled-integer associative reducer and late-die retraction engine."""

from zrb2_sinter_porosity.boride_shard_sum.contracts import (
    FIXED_SCALE,
    CavityContribution,
    RetractionDelta,
    ShardAccumulator,
    ShardSumConfig,
    ShardSummary,
)
from zrb2_sinter_porosity.boride_shard_sum.service import (
    BorideShardSumService,
    from_fixed,
    merge_accumulators,
    to_fixed,
)

__all__ = [
    "BorideShardSumService",
    "CavityContribution",
    "FIXED_SCALE",
    "RetractionDelta",
    "ShardAccumulator",
    "ShardSumConfig",
    "ShardSummary",
    "from_fixed",
    "merge_accumulators",
    "to_fixed",
]

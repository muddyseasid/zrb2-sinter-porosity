"""Two-pass sample-anchor offset-invariant feature scaling for ZrB2 hot-press readings."""

from zrb2_sinter_porosity.porosity_center_norm.contracts import (
    FEATURE_NAMES,
    FeatureAnchorStats,
    NormBatchOutput,
    NormConfig,
    NormEpochSnapshot,
    NormalizedCavityVector,
)
from zrb2_sinter_porosity.porosity_center_norm.service import (
    PorosityCenterNormService,
    merge_anchor_stats,
)

__all__ = [
    "FEATURE_NAMES",
    "FeatureAnchorStats",
    "NormBatchOutput",
    "NormConfig",
    "NormEpochSnapshot",
    "NormalizedCavityVector",
    "PorosityCenterNormService",
    "merge_anchor_stats",
]

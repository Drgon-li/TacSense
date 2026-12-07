"""TacSense Dual Tiny and Dual Base encoders."""
from torch import nn

from .common import validate_v4_inputs
from .frame_branch import V4FrameBranch
from .fusion import SummaryQueryPool, SummaryTransformerFusion
from .taxel_branch import V4TaxelBranch


class DualEncoder(nn.Module):
    def __init__(self, *, width: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.frame_branch = V4FrameBranch(
            d_model=width, num_layers=2, num_heads=4, dropout=dropout, use_delta=False,
        )
        self.taxel_branch = V4TaxelBranch(
            d_model=width, num_heads=4, temporal_num_layers=1,
            spatial_num_layers=1, dropout=dropout, use_delta=False,
        )
        self.temporal_query_pool = SummaryQueryPool(width, 4, 4, dropout)
        self.spatial_query_pool = SummaryQueryPool(width, 4, 4, dropout)
        self.fusion = SummaryTransformerFusion(
            width, width, query_count=4, heads=2 if width == 64 else 4,
            ffn_dim=4 * width, layers=1, dropout=dropout, use_base_residual=True,
        )

    def forward(self, values, *, valid_mask=None):
        values, _, valid = validate_v4_inputs(values, None, valid_mask, None)
        frame = self.frame_branch(values, None, valid, None)
        taxel = self.taxel_branch(values, None, valid, None)
        temporal, _ = self.temporal_query_pool(frame["temporal_tokens"], valid.any(dim=-1))
        spatial, _ = self.spatial_query_pool(taxel["taxel_tokens"], valid.any(dim=1))
        latent, _ = self.fusion(temporal, spatial)
        return latent

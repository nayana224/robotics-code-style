# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Pure PyTorch neural network architecture template."""

import torch
import torch.nn as nn

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_INPUT_DIM: int = 3
DEFAULT_HIDDEN_DIM: int = 64
DEFAULT_OUTPUT_DIM: int = 3
MODEL_INPUT_FRAME: str = "camera_optical_frame"
MODEL_OUTPUT_FRAME: str = "camera_optical_frame"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
class SampleNet(nn.Module):
    """Minimal PointNet-style MLP encoder predicting a 3D target vector."""

    def __init__(
        self,
        input_dim: int = DEFAULT_INPUT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        output_dim: int = DEFAULT_OUTPUT_DIM,
    ) -> None:
        super().__init__()
        self.point_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """Predict 3D target coordinates from a batch of point clouds.

        Args:
            points: shape=(B, N, 3), dtype=float32, frame=camera_optical_frame [m].

        Returns:
            Predicted target: shape=(B, 3), dtype=float32, frame=camera_optical_frame [m].
        """
        features = self.point_encoder(points)  # (B, N, H)
        pooled, _ = torch.max(features, dim=1)  # (B, H)
        output = self.head(pooled)  # (B, 3) [m] in camera_optical_frame
        return output


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    model = SampleNet()
    dummy_points = torch.randn(2, 1024, 3, dtype=torch.float32)  # (B, N, 3) [m] in camera_optical_frame
    out = model(dummy_points)  # (B, 3) [m] in camera_optical_frame
    print(f"SampleNet output: {tuple(out.shape)} {out.dtype} ({MODEL_OUTPUT_FRAME})")

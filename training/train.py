# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Training entry point (Header -> Config -> Core -> Main)."""

import argparse
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from core.data.dataset import SamplePointCloudDataset
from core.models.sample_net import SampleNet

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_CONFIG_PATH: str = "configs/model.yaml"
INPUT_FRAME: str = "camera_optical_frame"
TARGET_FRAME: str = "camera_optical_frame"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML training configuration.

    Args:
        config_path: Path to model.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch.

    Args:
        model: SampleNet mapping (B, N, 3) -> (B, 3) in camera_optical_frame.
        loader: DataLoader yielding dicts with "points" (B, N, 3) and "target" (B, 3).
        optimizer: PyTorch optimizer.
        criterion: Loss function.
        device: Target compute device.

    Returns:
        Mean scalar training loss for the epoch.
    """
    model.train()
    total_loss = 0.0

    for batch in loader:
        points = batch["points"].to(device)  # (B, N, 3) float32 [m] in camera_optical_frame
        target = batch["target"].to(device)  # (B, 3) float32 [m] in camera_optical_frame

        optimizer.zero_grad()
        pred = model(points)  # (B, 3) float32 [m] in camera_optical_frame
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())

    return total_loss / max(len(loader), 1)


def run_training(config_path: str | Path, max_epochs: int | None = None) -> Path:
    """Execute full training loop and save checkpoint.

    Args:
        config_path: Path to model.yaml.
        max_epochs: Optional epoch override for quick smoke tests.

    Returns:
        Saved checkpoint file path.
    """
    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    paths_cfg = cfg["paths"]

    torch.manual_seed(int(train_cfg["seed"]))
    requested_device = train_cfg.get("device", "cpu")
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")

    dataset = SamplePointCloudDataset(
        data_dir=paths_cfg["train_data_dir"],
        num_points=int(model_cfg["num_points"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=0,
    )

    model = SampleNet(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        output_dim=int(model_cfg["output_dim"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    criterion = nn.MSELoss()

    epochs = max_epochs if max_epochs is not None else int(train_cfg["epochs"])
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, criterion, device)
        print(f"[Epoch {epoch:03d}/{epochs:03d}] train_mse={loss:.6f}")

    ckpt_path = Path(paths_cfg["checkpoint_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SampleNet using configs/model.yaml.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--epochs", type=int, default=2, help="Override epoch count.")
    args = parser.parse_args()

    saved_path = run_training(args.config, max_epochs=args.epochs)
    print(f"Checkpoint saved to: {saved_path}")

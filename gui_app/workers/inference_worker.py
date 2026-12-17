# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""Background inference worker preventing UI main-thread blocking."""

from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any

import numpy as np

from core.predictor import Predictor

try:
    from PySide6.QtCore import QThread, Signal
except ImportError:  # Allows syntax check and headless unit stub without Qt.
    QThread = object  # type: ignore[misc, assignment]

    def Signal(*_args: Any, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return None

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_MODEL_CONFIG: str = "configs/model.yaml"
DEFAULT_MAX_QUEUE_SIZE: int = 2
QUEUE_POLL_TIMEOUT_SEC: float = 0.1


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
class InferenceWorker(QThread):
    """Dedicated background thread executing core.predictor.Predictor."""

    result_ready = Signal(object)  # Emits (3,) float32 [m] in base_link
    error_occurred = Signal(str)

    def __init__(
        self,
        model_config_path: str | Path = DEFAULT_MODEL_CONFIG,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
    ) -> None:
        super().__init__()
        self.predictor = Predictor(model_config_path=model_config_path)
        self._queue: Queue[np.ndarray] = Queue(maxsize=max_queue_size)
        self._running: bool = False

    def submit(self, points: np.ndarray) -> None:
        """Enqueue latest point cloud, dropping stale frames if queue is full.

        Args:
            points: shape=(M, 3), dtype=float32, frame=camera_optical_frame [m].
        """
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except Empty:
                pass
        try:
            self._queue.put_nowait(points)
        except Full:
            pass

    def stop(self) -> None:
        """Request graceful termination of the worker loop."""
        self._running = False

    def run(self) -> None:
        """Worker thread loop: dequeue -> core.predict -> emit result signal."""
        self._running = True
        while self._running:
            try:
                points = self._queue.get(timeout=QUEUE_POLL_TIMEOUT_SEC)  # (M, 3) [m] in camera_optical_frame
            except Empty:
                continue

            try:
                target_xyz = self.predictor.predict(points)  # (3,) [m] in base_link
                self.result_ready.emit(target_xyz)
            except Exception as exc:
                self.error_occurred.emit(str(exc))


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    predictor = Predictor(model_config_path=DEFAULT_MODEL_CONFIG)
    dummy_points = np.random.randn(256, 3).astype(np.float32)  # (M, 3) [m] in camera_optical_frame
    out = predictor.predict(dummy_points)  # (3,) [m] in base_link
    print(f"InferenceWorker core check: output={out.shape} {out.dtype}")

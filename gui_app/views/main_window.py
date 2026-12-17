# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""GUI main window view (layout & display only; zero AI inference or blocking I/O)."""

from typing import Any, Dict

import numpy as np

try:
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget
except ImportError:  # Allows syntax check and headless inspection without Qt.
    QMainWindow = object  # type: ignore[misc, assignment]
    QWidget = Any  # type: ignore[misc, assignment]
    QVBoxLayout = Any  # type: ignore[misc, assignment]
    QLabel = Any  # type: ignore[misc, assignment]
    QPushButton = Any  # type: ignore[misc, assignment]

    def Signal(*_args: Any, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return None

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_DISPLAY_FRAME: str = "base_link"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
class MainWindow(QMainWindow):
    """View layer: emits user intent signals and renders worker results."""

    inference_requested = Signal(object)  # Emits (M, 3) float32 [m] in camera_optical_frame

    def __init__(self, app_cfg: Dict[str, Any]) -> None:
        super().__init__()
        win_cfg = app_cfg["window"]
        self.display_frame: str = app_cfg["visualization"]["display_frame"]

        self.setWindowTitle(win_cfg["title"])
        self.resize(int(win_cfg["width"]), int(win_cfg["height"]))

        self.status_label = QLabel("Status: Idle")
        self.result_label = QLabel(f"Target ({self.display_frame}): N/A")
        self.run_button = QPushButton("Run Sample Inference")
        self.run_button.clicked.connect(self._on_run_clicked)

        layout = QVBoxLayout()
        layout.addWidget(self.status_label)
        layout.addWidget(self.result_label)
        layout.addWidget(self.run_button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def _on_run_clicked(self) -> None:
        """Emit a sample point cloud to the background worker (non-blocking)."""
        self.status_label.setText("Status: Running inference in worker thread...")
        dummy_points = np.random.randn(512, 3).astype(np.float32)  # (M, 3) [m] in camera_optical_frame
        self.inference_requested.emit(dummy_points)

    def update_prediction(self, target_xyz: np.ndarray) -> None:
        """Render prediction result received from InferenceWorker.

        Args:
            target_xyz: shape=(3,), dtype=float32, frame=base_link [m].
        """
        xyz = np.asarray(target_xyz, dtype=np.float32).reshape(3)  # (3,) [m] in base_link
        self.status_label.setText("Status: Ready")
        self.result_label.setText(
            f"Target ({self.display_frame}): x={xyz[0]:.4f}, y={xyz[1]:.4f}, z={xyz[2]:.4f} [m]"
        )

    def show_error(self, message: str) -> None:
        """Display worker error message without crashing the UI."""
        self.status_label.setText(f"Status: Error - {message}")


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    print(f"MainWindow view template ready (display_frame={DEFAULT_DISPLAY_FRAME}).")

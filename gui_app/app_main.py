# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
"""GUI application entry point wiring views/ and workers/ via configs/app.yaml."""

import sys
from pathlib import Path
from typing import Any, Dict

import yaml

from gui_app.views.main_window import MainWindow
from gui_app.workers.inference_worker import InferenceWorker

try:
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
DEFAULT_APP_CONFIG: str = "configs/app.yaml"


# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
def load_app_config(config_path: str | Path = DEFAULT_APP_CONFIG) -> Dict[str, Any]:
    """Load GUI YAML configuration.

    Args:
        config_path: Path to app.yaml.

    Returns:
        Parsed GUI configuration dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def launch_app(config_path: str | Path = DEFAULT_APP_CONFIG) -> int:
    """Instantiate Qt app, wire MainWindow <-> InferenceWorker, and start event loop.

    Args:
        config_path: Path to app.yaml.

    Returns:
        Process exit code.
    """
    app_cfg = load_app_config(config_path)
    if QApplication is None:
        print(f"PySide6 is not installed. Loaded GUI config: {app_cfg['window']['title']}")
        return 0

    app = QApplication(sys.argv)
    window = MainWindow(app_cfg=app_cfg)
    worker = InferenceWorker(
        model_config_path=app_cfg["inference"]["model_config_path"],
        max_queue_size=int(app_cfg["inference"]["max_queue_size"]),
    )

    window.inference_requested.connect(worker.submit)
    worker.result_ready.connect(window.update_prediction)
    worker.error_occurred.connect(window.show_error)
    app.aboutToQuit.connect(worker.stop)

    worker.start()
    window.show()
    exit_code = app.exec()

    worker.stop()
    worker.wait()
    return int(exit_code)


# ==============================================================================
# 4. MAIN
# ==============================================================================
if __name__ == "__main__":
    raise SystemExit(launch_app(DEFAULT_APP_CONFIG))

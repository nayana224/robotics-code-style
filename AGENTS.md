# AGENTS.md — Robotics · AI · GUI Code Style & Architecture Rules

Follow these rules strictly whenever creating or modifying code in this repository.

---

## 1. Core Architecture ("One Core, Three Interfaces")

- **Single Source of Truth (`core/`)**:
  - `core/` MUST contain **pure Python / PyTorch / NumPy** only.
  - **NEVER** import `rclpy`, ROS message types, `PySide6`, `PyQt`, `tkinter`, or any GUI/middleware library inside `core/`.
  - Expose inference through a single entry point: `core.predictor.Predictor.predict(input) -> output`.
- **Strict Import Boundaries**:
  - `training/`, `ros2_ws/`, and `gui_app/` may import from `core/` and their own subpackage **only**.
  - **NEVER** import across interfaces (e.g., `ros2_ws/` must NOT import `gui_app/` or `training/`; `gui_app/` must NOT import `ros2_ws/` or `training/`).
- **Zero Hardcoding (`configs/*.yaml`)**:
  - All hyperparameters, topic names, coordinate frame IDs, control rates (Hz), and file paths MUST live in `configs/*.yaml` (`model.yaml`, `ros_topics.yaml`, `app.yaml`).

---

## 2. Python File 4-Section Structure

Every `.py` file MUST use the exact 4-section layout from top to bottom:

```python
# ==============================================================================
# 1. IMPORTS & HEADER
# ==============================================================================
# Project-root absolute imports ONLY (e.g. `from core.predictor import Predictor`).
# Relative imports (`from ..xxx` or `from .xxx`) are FORBIDDEN.

# ==============================================================================
# 2. CONSTANTS / WIRING
# ==============================================================================
# Module constants, default config paths, topic wiring tables, coordinate frames.

# ==============================================================================
# 3. CORE LOGIC
# ==============================================================================
# Classes and core functions.

# ==============================================================================
# 4. MAIN
# ==============================================================================
# `if __name__ == "__main__":` entry point or minimal smoke test / stub.
```

---

## 3. Comments & Docstring Rules

- **No obvious comments**: Do NOT explain self-evident Python syntax.
- **Mandatory Shape & Frame annotations**:
  - Annotate every non-trivial tensor/array transformation with its `shape`, unit, and coordinate `frame`:
    ```python
    points = normalize_pointcloud(raw_points)  # (N, 3) [m] in camera_optical_frame
    ```
  - Every core function docstring MUST specify `shape`, `dtype`, and `frame` in `Args` and `Returns`:
    ```python
    """Transform 3D points from source_frame to target_frame.

    Args:
        points: shape=(N, 3), dtype=float32, frame=camera_optical_frame [m].
        transform_4x4: shape=(4, 4), dtype=float32, frame=camera_optical_frame->base_link.

    Returns:
        Transformed points: shape=(N, 3), dtype=float32, frame=base_link [m].
    """
    ```

---

## 4. ROS 2 Node Rules (`ros2_ws/`)

- **Message Conversion (`converters.py`)**: Keep all `ROS msg <-> numpy/torch` conversions isolated in `converters.py`.
- **Top Wiring Table (`main_node.py`)**: Declare all SUB/PUB topics, message types, and frames in a readable table in Section `2. CONSTANTS / WIRING`.
- **Buffer-Only Callbacks (`_cb_*`)**: Subscription callbacks MUST ONLY store the latest incoming message/data into an instance buffer. **NEVER** run heavy math, pointcloud unpacking, or AI inference inside `_cb_*`.
- **Linear Execution (`run_loop()`)**: Place the entire `buffer -> convert -> core.predict -> publish` pipeline in a single timer callback `run_loop()` so control flow reads top-to-bottom.

---

## 5. GUI Rules (`gui_app/`)

- **View / Worker Separation**:
  - `gui_app/views/`: UI layout, widget updates, and user signals ONLY.
  - `gui_app/workers/`: Background threads (`QThread`) handling `core.predictor.Predictor` inference or I/O.
- **Non-Blocking Main Thread**: NEVER run model inference, heavy preprocessing, or blocking communication on the GUI main thread. Drop stale queued frames (`max_queue_size`) to prevent UI lag.

---

## 6. Agent Pre-Commit Checklist

1. Are all imports absolute from the repository root (zero `..` relative imports)?
2. Is `core/` 100% free of ROS 2 and GUI imports?
3. Are `training/`, `ros2_ws/`, and `gui_app/` completely decoupled from each other?
4. Does every `.py` file follow the 4-section `# ===...===` layout?
5. Do all tensor/array variables and docstrings state `shape`, `dtype`, and `frame`?
6. Are all configs externalized to `configs/*.yaml`?
7. Do all `.py` files pass `python3 -m py_compile` with zero syntax errors?

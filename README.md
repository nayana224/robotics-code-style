# Robotics · AI · GUI Code Style & Architecture Template

로보틱스·AI·GUI 프로젝트에서 **구조가 한눈에 보이고, 데이터와 좌표계의 출처를 1초 만에 추적할 수 있도록** 설계된 표준 템플릿 레포지토리입니다.

## 핵심 철학: "알맹이(Core)는 하나, 껍데기(Interface)는 세 개"

- **`core/` (알맹이)**: ROS 2(`rclpy`)나 GUI 프레임워크에 전혀 의존하지 않는 순수 Python / PyTorch / NumPy 코드만 위치합니다.
- **`training/`, `ros2_ws/`, `gui_app/` (껍데기 3개)**: 오직 `core/`와 `configs/`만 참조하며, **서로를 직접 import하지 않습니다.**
- **`configs/*.yaml`**: 모든 하이퍼파라미터, ROS 토픽명, 좌표계(Frame)명, 경로를 코드 외부로 분리합니다.

---

## 전체 시스템 아키텍처 & 의존성 흐름

```mermaid
flowchart TD
    subgraph CFG["configs/ (Single Source of Config)"]
        M_YAML["model.yaml<br/>(hyperparams, shapes, paths)"]
        R_YAML["ros_topics.yaml<br/>(topics, frames, Hz, extrinsics)"]
        A_YAML["app.yaml<br/>(window, refresh, queue)"]
    end

    subgraph CORE["core/ (Pure Python / PyTorch / NumPy)"]
        DATA["data/dataset.py<br/>(loading & preprocessing)"]
        MODEL["models/sample_net.py<br/>(neural network)"]
        COORDS["utils/coords.py<br/>(frame transforms)"]
        PRED["predictor.py<br/>predict(input) -> output"]
        DATA --> PRED
        MODEL --> PRED
        COORDS --> PRED
    end

    subgraph IF_TRAIN["training/ (Interface 1: Offline ML)"]
        TRAIN["train.py"]
        EVAL["eval.py"]
    end

    subgraph IF_ROS["ros2_ws/ (Interface 2: Robot Runtime)"]
        CONV["converters.py<br/>(ROS msg <-> numpy)"]
        NODE["main_node.py<br/>(WIRING + _cb_* + run_loop)"]
        CONV --> NODE
    end

    subgraph IF_GUI["gui_app/ (Interface 3: Operator UI)"]
        VIEW["views/main_window.py<br/>(UI layout only)"]
        WORKER["workers/inference_worker.py<br/>(background QThread)"]
        APP["app_main.py<br/>(wiring entry)"]
        APP --> VIEW
        APP --> WORKER
        VIEW <-->|"Qt Signals (non-blocking)"| WORKER
    end

    M_YAML --> CORE
    M_YAML --> IF_TRAIN
    R_YAML --> IF_ROS
    A_YAML --> IF_GUI

    DATA --> TRAIN
    MODEL --> TRAIN
    PRED --> EVAL
    PRED --> NODE
    COORDS --> NODE
    PRED --> WORKER
```

---

## 디렉토리 구조

```text
robotics-code-style/
├── AGENTS.md                       # AI 코딩 에이전트용 아키텍처 & 스타일 규칙
├── README.md                       # 아키텍처 다이어그램 및 사용 가이드
├── configs/
│   ├── model.yaml                  # 모델 하이퍼파라미터, 입출력 shape, 경로
│   ├── ros_topics.yaml             # ROS 2 토픽명, frame_id, 제어 주기(Hz), 외적 보정
│   └── app.yaml                    # GUI 창 및 워커 큐 설정
├── core/
│   ├── __init__.py
│   ├── data/dataset.py             # 순수 데이터 로딩/전처리
│   ├── models/sample_net.py        # 순수 PyTorch 네트워크 정의
│   ├── utils/coords.py             # 좌표계 변환 유틸 (shape/frame 주석)
│   └── predictor.py                # 단일 추론 인터페이스: predict(input) -> output
├── training/
│   ├── train.py                    # 학습 실행 입구
│   └── eval.py                     # 평가 실행 입구
├── ros2_ws/
│   └── src/robot_bridge/
│       ├── converters.py           # ROS msg <-> numpy/torch 변환 전담
│       └── main_node.py            # WIRING 표 + 버퍼 콜백(_cb_*) + run_loop()
└── gui_app/
    ├── views/main_window.py        # 화면 배치 전담 (추론 금지)
    ├── workers/inference_worker.py # 백그라운드 추론 스레드
    └── app_main.py                 # GUI 실행 입구
```

---

## 새 프로젝트에서 활용하는 방법

### 1. 템플릿 복제 및 초기화

```bash
git clone https://github.com/nayana224/robotics-code-style.git my-new-robot-project
cd my-new-robot-project
rm -rf .git && git init
```

### 2. AI 에이전트와 협업하기 (`AGENTS.md`)

레포지토리 루트의 [`AGENTS.md`](AGENTS.md)를 그대로 유지하세요. AI 에이전트(Antigravity, Codex, Claude Code 등)에게 기능을 요청할 때:

- 모든 `.py` 파일이 **4단 구분(`1. IMPORTS & HEADER` → `2. CONSTANTS / WIRING` → `3. CORE LOGIC` → `4. MAIN`)**을 자동 준수합니다.
- `core/`에 ROS 2나 GUI 코드가 섞이는 것을 방지합니다.
- 모든 텐서/배열에 `shape`, `dtype`, `frame` 주석이 일관되게 유지됩니다.

### 3. 빠른 실행 예시

프로젝트 루트에서 `PYTHONPATH=.` 를 지정해 각 모듈을 독립적으로 실행하거나 스텁 테스트할 수 있습니다.

```bash
# 1) Core 좌표계 변환 & 추론 단위 테스트
PYTHONPATH=. python3 core/utils/coords.py
PYTHONPATH=. python3 core/predictor.py

# 2) 학습 & 평가 스텁 실행
PYTHONPATH=. python3 training/train.py --config configs/model.yaml --epochs 2
PYTHONPATH=. python3 training/eval.py --config configs/model.yaml

# 3) ROS 2 노드 실행 (ROS 2 미설치 환경에서는 WIRING 설정 출력)
PYTHONPATH=. python3 ros2_ws/src/robot_bridge/main_node.py

# 4) GUI 앱 실행
PYTHONPATH=. python3 gui_app/app_main.py
```

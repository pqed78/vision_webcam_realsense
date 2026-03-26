# Real-time Segmentation & Detection (RGB-D Intel RealSense D455)

이 프로젝트는 **Intel RealSense D455** 카메라와 **RT-DETR**, **SAM(Segment Anything Model)**을 결합하여 실시간 객체 탐지(Detection), 세그멘테이션(Segmentation), 그리고 거리 측정(Depth) 기능을 제공합니다.

---

## 🚀 주요 특징 (Features)

1.  **Intel RealSense D455 최적화**: RGB 프레임과 Depth 프레임을 정렬(Align)하여 물체와의 정확한 거리를 측정합니다.
2.  **하이브리드 파이프라인**: **RT-DETR**로 빠르게 물체를 찾고, **SAM**으로 정교하게 마스크를 생성합니다.
3.  **실시간 거리 측정**: 세그멘테이션 마스크 영역 내의 Depth 데이터를 분석하여 물체까지의 중앙값 거리를 미터(m) 단위로 표시합니다.
4.  **시각화 최적화**:
    *   **종류별 고유 색상**: 각 클래스(사람, 컵 등)마다 고유한 색상의 마스크와 텍스트를 적용합니다.
    *   **밝기 조절**: `BRIGHTNESS_GAIN` 설정을 통해 어두운 환경에서도 명확한 화면을 제공합니다.
    *   **Depth Colormap**: 오른쪽 화면에 Jet 컬러맵이 적용된 Depth 영상을 동시에 출력합니다.

---

## ⚖️ 상업용 사용 가이드 (Commercial Use Classification)

프로젝트의 파일들은 사용된 라이브러리에 따라 라이선스가 다릅니다. 상업적 용도로 사용 시 아래 구분을 확인하시기 바랍니다.

### ✅ 1. 완전 무료 상업용 버전 (Apache 2.0 / MIT)
소스 코드 공개 의무 없이 자유롭게 상업적 제품에 포함할 수 있는 파일들입니다.

- **`realsense_sam_detr_clean_best.py` (권장)**:
  - **구성**: RT-DETR + **Original SAM (ViT-H)**
  - **특징**: 최고 수준의 세그멘테이션 정확도를 제공하며, Apache 2.0 라이선스만 사용합니다.
- **`realsense_sam_detr.py`**:
  - **구성**: RT-DETR + **MobileSAM**
  - **특징**: 가볍고 빠르며 상업적으로 안전합니다. 저사양 환경에 적합합니다.
- **`webcam_rtdetr_sam.py`**: 일반 웹캠용 하이브리드 데모입니다.

### ⚠️ 2. 제약/조건부 상업용 버전 (AGPL-3.0)
이 파일들은 `ultralytics` 라이브러리를 사용하므로, 상업적 이용 시 **전체 소스 코드를 공개**하거나 Ultralytics로부터 **상업용 라이선스를 구매**해야 합니다.

- **`realsense_sam_detr_best.py`**:
  - **구성**: RT-DETR + **SAM 2 (Large)**
  - **특징**: 최신 SAM 2 모델을 사용하여 매우 빠르고 정확하지만, `ultralytics` 라이브러리 라이선스(AGPL)의 영향을 받습니다.
- **`webcam_yolo.py`**: YOLOv8 기반 실시간 세그멘테이션.

---

## 🛠️ 설치 및 준비 (Setup)

1.  **기본 의존성 설치**:
    ```bash
    uv pip install torch torchvision opencv-python transformers pyrealsense2
    ```
2.  **SAM 라이브러리 설치 (Clean Best용)**:
    ```bash
    uv pip install git+https://github.com/facebookresearch/segment-anything.git
    ```
3.  **RealSense SDK**: Intel RealSense D455 카메라가 연결되어 있어야 합니다.

---

## 💻 실행 방법 (Usage)

### 1. 상업용 고성능 RealSense 데모 (D455 전용)
```bash
# 최상위 성능 (SAM ViT-H 사용, Apache 2.0)
python realsense_sam_detr_clean_best.py

# 고성능 (SAM 2 사용, AGPL 라이선스 주의)
python realsense_sam_detr_best.py
```

### 2. 일반 웹캠 데모
```bash
# 종류별 다른 색상 마스크 적용 버전
python webcam_rtdetr_sam.py
```

---

## 📂 파일 구조 요약

- **`realsense_*.py`**: Intel RealSense D455 카메라를 위한 RGB-D 통합 스크립트.
- **`webcam_*.py`**: 일반 USB 웹캠을 위한 실시간 탐지/분할 스크립트.
- **`MobileSAM/`**: MobileSAM 오픈소스 저장소 (경량화 모델용).

## 기술 스택
- **Language**: Python 3.10
- **Framework**: PyTorch
- **Models**: RT-DETR, SAM (ViT-H, SAM 2), MobileSAM
- **Libraries**: pyrealsense2, OpenCV, Transformers, Segment Anything

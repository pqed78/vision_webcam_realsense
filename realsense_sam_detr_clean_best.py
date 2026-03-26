import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
import numpy as np
import os
import urllib.request
import pyrealsense2 as rs
from PIL import Image
from transformers import AutoImageProcessor, RTDetrForObjectDetection
from segment_anything import sam_model_registry, SamPredictor

# ==========================================
# 🎯 설정 변수 (모두 상업용 무료 - Apache 2.0)
TARGET_LABELS = ['person', 'cup', 'bottle', 'cell phone', 'chair', 'mouse', 'keyboard', 'laptop'] 
BRIGHTNESS_GAIN = 30  # 밝기 조절 (0~100)

# 🎨 종류별 색상 팔레트 생성
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8).tolist()

# 🚀 고성능 SAM 모델 설정 (ViT-Huge)
# MobileSAM보다 훨씬 무겁지만 정확도가 최상급입니다.
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
SAM_MODEL_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_TYPE = "vit_h"
# ==========================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'실행 장치: {device}')

# 1. RT-DETR 로드 (객체 검출용)
print('RT-DETR (Apache 2.0) 모델 불러오는 중...')
processor = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
det_model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd").to(device)

# 2. Original SAM ViT-H 로드 (고성밀 세그멘테이션용)
print(f'SAM ViT-H (Apache 2.0) 체크포인트 확인 중...')
if not os.path.exists(SAM_CHECKPOINT):
    print("SAM ViT-H 가중치를 다운로드합니다 (약 2.4GB, 처음 한 번만 수행)...")
    urllib.request.urlretrieve(SAM_MODEL_URL, SAM_CHECKPOINT)

sam_model = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT).to(device=device)
sam_predictor = SamPredictor(sam_model)

# 3. RealSense 설정
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
align_to = rs.stream.color
align = rs.align(align_to)

print("RealSense D455 'CLEAN BEST' 시작! (ESC 종료)")

try:
    while True:
        # 프레임 획득
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # 밝기 조절
        if BRIGHTNESS_GAIN != 0:
            color_image = cv2.convertScaleAbs(color_image, alpha=1.0, beta=BRIGHTNESS_GAIN)

        display_frame = color_image.copy()
        
        # BGR -> RGB
        rgb_frame = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        # A. RT-DETR로 박스 찾기
        inputs = processor(images=pil_image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = det_model(**inputs)

        target_sizes = torch.tensor([pil_image.size[::-1]])
        results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.5)[0]

        # B. SAM 세팅 (프레임당 1회)
        sam_predictor.set_image(rgb_frame)

        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_id_int = label_id.item()
            label_name = det_model.config.id2label[label_id_int]
            
            if label_name in TARGET_LABELS:
                box_np = box.cpu().numpy() # [x1, y1, x2, y2]
                
                # C. SAM으로 정교한 마스크 따기
                masks, _, _ = sam_predictor.predict(
                    box=box_np,
                    multimask_output=False
                )
                mask = masks[0]
                
                # D. 거리(Depth) 측정
                mask_depths = depth_image[mask > 0]
                if len(mask_depths) > 0:
                    valid_depths = mask_depths[mask_depths > 0]
                    if len(valid_depths) > 0:
                        dist = np.median(valid_depths) * 0.001
                        dist_str = f"{dist:.2f}m"
                    else: dist_str = "N/A"
                else: dist_str = "N/A"

                # E. 시각화 (종류별 색상 적용)
                color = COLORS[label_id_int % len(COLORS)]
                
                color_mask = np.zeros_like(display_frame, dtype=np.uint8)
                color_mask[mask > 0] = color
                display_frame = cv2.addWeighted(display_frame, 0.7, color_mask, 0.3, 0)
                
                # 윤곽선
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display_frame, contours, -1, color, 2)
                
                # 텍스트 정보
                cv2.putText(display_frame, f"{label_name}: {dist_str}", 
                            (int(box_np[0]), int(box_np[1]) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Depth 이미지 시각화
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        
        # 합치기
        combined_image = np.hstack((display_frame, depth_colormap))

        cv2.imshow('RealSense D455: RT-DETR + SAM ViT-H (Apache 2.0)', combined_image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()

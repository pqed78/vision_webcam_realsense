import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
import numpy as np
import os
import pyrealsense2 as rs
from PIL import Image
from transformers import AutoImageProcessor, RTDetrForObjectDetection
from ultralytics import SAM # SAM 2 및 오리지널 SAM 지원

# ==========================================
# 🎯 설정 변수
TARGET_LABELS = ['person', 'cup', 'bottle', 'cell phone', 'chair', 'mouse', 'keyboard', 'laptop'] 
BRIGHTNESS_GAIN = 30  # 밝기 증가값

# 🎨 종류별 색상 팔레트 생성 (고정된 색상)
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8).tolist()

# 🚀 세그멘테이션 모델 설정 (MobileSAM보다 훨씬 정확한 SAM 2 Large 사용)
# 'sam2_h.pt' (Huge): 가장 정확하지만 무거움
# 'sam2_l.pt' (Large): 정확도와 속도의 균형이 좋음 (Best 추천)
# 'sam2_b.pt' (Base): 좀 더 빠름
SAM_MODEL_TYPE = "sam2.1_b.pt" 
# ==========================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'실행 장치: {device}')

# 1. RT-DETR 로드 (객체 검출용)
print(f'RT-DETR 모델 불러오는 중...')
processor = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
det_model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd").to(device)

# 2. SAM 2 로드 (고정밀 세그멘테이션용)
print(f'SAM 2 모델 ({SAM_MODEL_TYPE}) 불러오는 중...')
# ultralytics의 SAM 클래스는 모델 파일이 없으면 자동으로 다운로드합니다.
sam_model = SAM(SAM_MODEL_TYPE)

# 3. RealSense 설정
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
align_to = rs.stream.color
align = rs.align(align_to)

print("RealSense D455 'BEST' 버전 시작! (ESC 종료)")

try:
    while True:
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

        # B. SAM 2를 위한 박스 데이터 준비
        all_boxes = []
        all_labels_info = []

        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_id_int = label_id.item()
            label_name = det_model.config.id2label[label_id_int]
            
            if label_name in TARGET_LABELS:
                # [x1, y1, x2, y2]
                box_np = box.cpu().numpy()
                all_boxes.append(box_np)
                all_labels_info.append({
                    "name": label_name,
                    "score": score.item(),
                    "id": label_id_int,
                    "box": box_np
                })

        # C. SAM 2로 한꺼번에 마스크 생성 (Batch 처리로 효율적)
        if len(all_boxes) > 0:
            # ultralytics SAM 2 사용
            # bboxes는 [x1, y1, x2, y2] 포맷의 리스트
            sam_results = sam_model.predict(rgb_frame, bboxes=all_boxes, device=device, verbose=False)
            
            # 각 결과 시각화
            for i, res in enumerate(sam_results):
                if res.masks is None: continue
                
                # 가장 신뢰도 높은 마스크 하나 선택
                mask = res.masks.data[0].cpu().numpy() # (H, W) boolean
                info = all_labels_info[i]
                
                # D. 거리(Depth) 측정
                mask_depths = depth_image[mask > 0]
                if len(mask_depths) > 0:
                    valid_depths = mask_depths[mask_depths > 0]
                    if len(valid_depths) > 0:
                        dist = np.median(valid_depths) * 0.001
                        dist_str = f"{dist:.2f}m"
                    else: dist_str = "N/A"
                else: dist_str = "N/A"

                # E. 시각화
                color = COLORS[info["id"] % len(COLORS)]
                
                # 마스크 오버레이
                color_mask = np.zeros_like(display_frame, dtype=np.uint8)
                color_mask[mask > 0] = color
                display_frame = cv2.addWeighted(display_frame, 0.7, color_mask, 0.3, 0)
                
                # 윤곽선
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display_frame, contours, -1, color, 2)
                
                # 정보 텍스트
                box = info["box"]
                cv2.putText(display_frame, f"{info['name']}: {dist_str}", 
                            (int(box[0]), int(box[1]) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Depth 이미지 시각화
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        
        # 합치기
        combined_image = np.hstack((display_frame, depth_colormap))

        cv2.imshow('RealSense D455 BEST (SAM 2 Large + RT-DETR)', combined_image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()

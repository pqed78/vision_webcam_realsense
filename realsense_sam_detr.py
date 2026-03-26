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
from mobile_sam import sam_model_registry, SamPredictor

# ==========================================
# 🎯 설정 변수
TARGET_LABELS = ['person', 'cup', 'bottle', 'cell phone', 'chair', 'mouse', 'keyboard', 'laptop'] 
BRIGHTNESS_GAIN = 100  # 밝기 증가값 (0~100 사이 권장)

# 🎨 종류별 색상 팔레트 생성
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8).tolist()
# ==========================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'실행 장치: {device}')

# 1. RT-DETR 로드 (HuggingFace)
print('RT-DETR 모델 불러오는 중...')
processor = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
det_model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd").to(device)

# 2. MobileSAM 로드
print('MobileSAM 모델 불러오는 중...')
chk_path = 'mobile_sam.pt'
if not os.path.exists(chk_path):
    print("MobileSAM 가중치 다운로드 중...")
    urllib.request.urlretrieve('https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt', chk_path)

sam_model = sam_model_registry['vit_t'](checkpoint=chk_path).to(device=device)
sam_model.eval()
predictor = SamPredictor(sam_model)

# 3. RealSense 설정
pipeline = rs.pipeline()
config = rs.config()

# RGB 및 Depth 스트림 활성화 (D455 권장 해상도)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# 파이프라인 시작
profile = pipeline.start(config)

# Depth를 Color에 정렬하기 위한 Align 객체 생성
align_to = rs.stream.color
align = rs.align(align_to)

print("RealSense D455 시작! (ESC 종료)")

try:
    while True:
        # 프레임 대기
        frames = pipeline.wait_for_frames()
        
        # Color와 Depth 프레임 정렬
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        # 이미지 데이터 변환 (NumPy 배열)
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # RGB 화면 밝기 조절 (beta 값이 밝기 증가량)
        if BRIGHTNESS_GAIN != 0:
            color_image = cv2.convertScaleAbs(color_image, alpha=1.0, beta=BRIGHTNESS_GAIN)

        # 시각화용 복사본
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

        # B. SAM 세팅
        predictor.set_image(rgb_frame)

        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_id_int = label_id.item()
            label_name = det_model.config.id2label[label_id_int]
            
            if label_name in TARGET_LABELS:
                box_np = np.array([box[0].item(), box[1].item(), box[2].item(), box[3].item()])
                
                # C. SAM으로 마스크 생성
                masks, _, _ = predictor.predict(box=box_np, multimask_output=False)
                mask = masks[0]
                
                # D. 거리(Depth) 측정 (마스크 영역의 중앙값 사용)
                mask_depths = depth_image[mask]
                if len(mask_depths) > 0:
                    valid_depths = mask_depths[mask_depths > 0]
                    if len(valid_depths) > 0:
                        dist = np.median(valid_depths) * 0.001 # mm -> m
                        dist_str = f"{dist:.2f}m"
                    else:
                        dist_str = "N/A"
                else:
                    dist_str = "N/A"

                # E. 시각화 (종류별 고유 색상 적용)
                color = COLORS[label_id_int % len(COLORS)]
                
                color_mask = np.zeros_like(display_frame, dtype=np.uint8)
                color_mask[mask] = color
                display_frame = cv2.addWeighted(display_frame, 0.7, color_mask, 0.3, 0)
                
                # 윤곽선
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display_frame, contours, -1, color, 2)
                
                # 텍스트 정보
                cv2.putText(display_frame, f"{label_name}: {dist_str}", 
                            (int(box[0]), int(box[1]) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Depth 이미지 시각화 (Jet Color Map)
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        
        # 두 화면 합치기
        combined_image = np.hstack((display_frame, depth_colormap))

        cv2.imshow('RealSense D455: RT-DETR + MobileSAM', combined_image)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()

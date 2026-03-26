import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
import numpy as np
import os
import urllib.request
from PIL import Image
from transformers import AutoImageProcessor, RTDetrForObjectDetection
from mobile_sam import sam_model_registry, SamPredictor

# ==========================================
# 🎯 마스크를 딸 타겟 물체를 설정하세요 (COCO 클래스 영단어)
TARGET_LABELS = ['person', 'cup', 'bottle', 'cell phone', 'chair', 'backpack', 'handbag'] 
# 🎨 종류별 색상 팔레트 생성 (고정된 색상)
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8).tolist()
# ==========================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'실행 장치: {device}')

# ... (중략: 모델 로드 부분은 동일) ...

# 1. RT-DETR 로드 (상업용 무료 박스 생성기)
print('RT-DETR 모델 불러오는 중...')
processor = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
det_model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd").to(device)

# 2. MobileSAM 로드 (상업용 무료 마스크 생성기)
print('MobileSAM 모델 불러오는 중...')
chk_path = 'mobile_sam.pt'
if not os.path.exists(chk_path):
    urllib.request.urlretrieve('https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt', chk_path)

sam_model = sam_model_registry['vit_t'](checkpoint=chk_path).to(device=device)
sam_model.eval()
predictor = SamPredictor(sam_model)

# 3. 웹캠 루프
cap = cv2.VideoCapture(0)
print(f"웹캠 시작! {TARGET_LABELS}을(를) 찾아 마스크를 씌웁니다. (ESC 종료)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)

    # A. RT-DETR로 박스 찾기
    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = det_model(**inputs)

    target_sizes = torch.tensor([pil_image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.6)[0]

    # B. 찾은 박스들을 SAM에게 넘겨주기 위해 이미지 세팅 (프레임당 1번만)
    predictor.set_image(rgb_frame)

    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        label_id_int = label_id.item()
        label_name = det_model.config.id2label[label_id_int]
        
        # 우리가 타겟으로 설정한 물체일 때만 SAM 실행
        if label_name in TARGET_LABELS:
            box_np = np.array([box[0].item(), box[1].item(), box[2].item(), box[3].item()])
            
            # C. SAM으로 정밀 마스크 따기
            masks, _, _ = predictor.predict(box=box_np, multimask_output=False)
            mask = masks[0]
            
            # D. 시각화 (종류별 고유 색상 적용)
            color = COLORS[label_id_int % len(COLORS)] # label_id에 따른 고유 색상
            
            color_mask = np.zeros_like(frame, dtype=np.uint8)
            color_mask[mask] = color
            frame = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)
            
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours, -1, color, 2) # 테두리도 같은 색상
            
            cv2.putText(frame, f"{label_name} ({score:.2f})", 
                        (int(box[0]), int(box[1]) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow('Ultimate Combo: RT-DETR + MobileSAM', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
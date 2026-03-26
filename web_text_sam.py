import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
import numpy as np
import urllib.request
import os
from PIL import Image
from mobile_sam import sam_model_registry, SamPredictor
from transformers import pipeline

# ==========================================
# 🎯 여기서 찾고 싶은 물체를 텍스트로 입력하세요!
SEARCH_TEXT = ["a human body", "bottle", "box"] # 예: 컵, 병, 상자 등
# ==========================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'실행 장치: {device}')

# 1. 텍스트 -> 박스 (OWL-ViT 로드)
print('텍스트 인식 AI(OWL-ViT) 불러오는 중...')
detector = pipeline(task="zero-shot-object-detection", model="google/owlvit-base-patch32", device=0 if device == 'cuda' else -1)

# 2. 박스 -> 마스크 (MobileSAM 로드)
chk_path = 'mobile_sam.pt'
if not os.path.exists(chk_path):
    print('MobileSAM 모델 다운로드 중...')
    urllib.request.urlretrieve('https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt', chk_path)

print('MobileSAM 불러오는 중...')
model = sam_model_registry['vit_t'](checkpoint=chk_path).to(device=device)
model.eval()
predictor = SamPredictor(model)

# 3. 웹캠 루프
cap = cv2.VideoCapture(0)
print(f"웹캠 시작! 텍스트 '{SEARCH_TEXT}'에 해당하는 물체를 찾습니다. (ESC 종료)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # BGR -> RGB 변환
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)

    # A. 텍스트를 기반으로 물체의 박스(Bounding Box) 찾기
    predictions = detector(pil_image, candidate_labels=SEARCH_TEXT)
    
    # 확률이 0.1(10%) 이상인 가장 확실한 물체 하나만 선택
    best_pred = None
    for p in predictions:
        if p['score'] > 0.1:
            best_pred = p
            break # 가장 점수 높은 첫 번째 결과만 사용

    if best_pred:
        # 박스 좌표 추출 [xmin, ymin, xmax, ymax]
        box = best_pred['box']
        input_box = np.array([box['xmin'], box['ymin'], box['xmax'], box['ymax']])
        label_name = best_pred['label']
        
        # B. MobileSAM에 이미지와 박스를 넘겨주고 마스크 따기
        predictor.set_image(rgb_frame)
        masks, _, _ = predictor.predict(box=input_box, multimask_output=False)
        
        mask = masks[0]
        
        # C. 결과 시각화
        # 1) 초록색 마스크 씌우기
        color_mask = np.zeros_like(frame, dtype=np.uint8)
        color_mask[mask] = [0, 255, 0]
        frame = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)
        
        # 2) 마스크 테두리선 그리기
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)
        
        # 3) 물체 이름과 박스 그리기
        cv2.rectangle(frame, (int(box['xmin']), int(box['ymin'])), (int(box['xmax']), int(box['ymax'])), (255, 0, 0), 2)
        cv2.putText(frame, f"{label_name} ({best_pred['score']:.2f})", 
                    (int(box['xmin']), int(box['ymin']) - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.imshow('Text to SAM', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
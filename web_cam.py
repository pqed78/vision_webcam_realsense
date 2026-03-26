import warnings
warnings.filterwarnings("ignore") # 모든 경고 메시지 숨기기

import cv2
import torch
import numpy as np
from mobile_sam import sam_model_registry, SamPredictor
import urllib.request
import os

# 1. 모델 가중치 다운로드 (약 40MB)
chk_path = 'mobile_sam.pt'
if not os.path.exists(chk_path):
    print('MobileSAM 모델 다운로드 중...')
    urllib.request.urlretrieve('https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt', chk_path)
# 2. 모델 설정 (GPU 권장)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'현재 장치: {device}')
model = sam_model_registry['vit_t'](checkpoint=chk_path).to(device=device)
model.eval()
predictor = SamPredictor(model)

# 3. 마우스 클릭 좌표 저장용
clicked_point = None

def mouse_callback(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

# 4. 웹캠 루프
cap = cv2.VideoCapture(0)
cv2.namedWindow('MobileSAM Webcam')
cv2.setMouseCallback('MobileSAM Webcam', mouse_callback)

print('웹캠 시작! 시편이나 큐브를 화면에 두고 클릭해 보세요. (ESC: 종료, R: 초기화)')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    if clicked_point:
        # SAM은 RGB 입력을 받습니다
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        predictor.set_image(rgb_frame)

        # 클릭한 지점을 프롬프트로 전달
        input_point = np.array([clicked_point])
        input_label = np.array([1]) # 1: Foreground(전경)

        masks, _, _ = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=False)

        # 결과 시각화 (마스크 씌우기)
        mask = masks[0]
        color_mask = np.zeros_like(frame, dtype=np.uint8)
        color_mask[mask] = [0, 255, 0] # 초록색으로 표시
        frame = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)
        
        # 경계선 그리기
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)
        
        # 클릭한 지점 표시
        cv2.circle(frame, clicked_point, 5, (0, 0, 255), -1)

    cv2.imshow('MobileSAM Webcam', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27: break
    elif key == ord('r'): clicked_point = None

cap.release()
cv2.destroyAllWindows()
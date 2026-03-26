import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, RTDetrForObjectDetection

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'실행 장치: {device}')

print('상업용 무료 RT-DETR 모델 불러오는 중... (처음엔 다운로드로 1~2분 소요될 수 있습니다)')
# Hugging Face에서 RT-DETR 모델 로드 (Apache 2.0)
processor = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd").to(device)

cap = cv2.VideoCapture(0)
print("웹캠 시작! (사람, 컵, 의자 등 80여 가지 사물을 인식합니다. ESC 종료)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # BGR -> RGB 변환 (모델 입력용)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)

    # 모델 추론
    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    # 결과 후처리 (확률 50% 이상인 것만 필터링)
    target_sizes = torch.tensor([pil_image.size[::-1]]) # (height, width)
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.5)[0]

    # 화면에 박스 그리기
    for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [int(i) for i in box.tolist()]
        label_name = model.config.id2label[label_id.item()] # 'person', 'cup' 등
        
        # 네모 박스 그리기 (초록색)
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        
        # 텍스트 넣기 (물체 이름과 정확도)
        text = f"{label_name} ({score:.2f})"
        cv2.putText(frame, text, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow('RT-DETR (Apache 2.0 License)', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
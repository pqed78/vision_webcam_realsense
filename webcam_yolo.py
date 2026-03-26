import cv2
from ultralytics import YOLO

# 1. YOLOv8 세그멘테이션 모델 로드 (가장 가벼운 n 모델, 필요시 s, m으로 올려서 정확도 향상 가능)
print("YOLOv8-seg 모델 불러오는 중...")
model = YOLO('yolov8m-seg.pt') 

# 2. 웹캠 시작
cap = cv2.VideoCapture(0)
print("웹캠 시작! (사람을 완벽하게 인식합니다. ESC 종료)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 3. 모델 예측 및 화면에 바로 그리기 (classes=[0]은 '사람'만 잡으라는 뜻)
    results = model(frame, classes=[0], verbose=False) 
    
    # 예측 결과를 원본 프레임에 합성하여 반환
    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8 Segmentation", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
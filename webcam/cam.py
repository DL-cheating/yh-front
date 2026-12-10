import os
import time
import cv2
import numpy as np
from collections import deque

MODEL_TYPE = "torch"
MODEL_PATH = "dl_model/models/pose_best.pt"
CLASS_NAMES = ["normal", "note", "pass", "look_around", "phone"]
IMG_SIZE = 224
CAM_INDEX = 0
PREDICT_EVERY = 2
SMOOTH_N = 7
SAVE_DIR = "saved_frames"
FACE_MODEL_PATH = "models/face_landmarker.task"
MAX_FACES = 2

os.makedirs(SAVE_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    print(f"[info] 모델 파일 없음 ({MODEL_PATH}) - 웹캠만 실행합니다.")
    MODEL_TYPE = "none"

if MODEL_TYPE == "torch":
    import torch
    import torchvision.models as models

    device = "cuda" if torch.cuda.is_available() else "cpu"
    obj = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if isinstance(obj, dict):
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        model.load_state_dict(obj)
    else:
        model = obj
    model.to(device).eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
elif MODEL_TYPE == "yolo":
    from ultralytics import YOLO
    model = YOLO(MODEL_PATH)

# ---- 얼굴 랜드마크 (MediaPipe) ----
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

FC = vision.FaceLandmarksConnections
FACE_PARTS = [  # (연결선, BGR 색)
    (FC.FACE_LANDMARKS_FACE_OVAL, (255, 255, 255)),
    (FC.FACE_LANDMARKS_LEFT_EYE, (0, 255, 0)),
    (FC.FACE_LANDMARKS_RIGHT_EYE, (0, 255, 0)),
    (FC.FACE_LANDMARKS_LEFT_IRIS, (0, 255, 255)),
    (FC.FACE_LANDMARKS_RIGHT_IRIS, (0, 255, 255)),
    (FC.FACE_LANDMARKS_LEFT_EYEBROW, (255, 200, 0)),
    (FC.FACE_LANDMARKS_RIGHT_EYEBROW, (255, 200, 0)),
    (FC.FACE_LANDMARKS_NOSE, (0, 165, 255)),
    (FC.FACE_LANDMARKS_LIPS, (0, 0, 255)),
]

face_landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=MAX_FACES,
    )
)
show_face = True
start_ms = time.time() * 1000


def draw_faces(img, faces):
    h, w = img.shape[:2]
    for lms in faces:
        pts = np.array([(int(p.x * w), int(p.y * h)) for p in lms])
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, "face", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for conns, color in FACE_PARTS:
            for c in conns:
                cv2.line(img, tuple(pts[c.start]), tuple(pts[c.end]), color, 1, cv2.LINE_AA)


cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise SystemExit("[error] 카메라를 열 수 없습니다. 카메라 권한(시스템 설정 > 개인정보 보호 및 보안 > 카메라)을 확인하세요.")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

history = deque(maxlen=SMOOTH_N)
label_text = ""
annotated = None
frame_idx = 0
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("[error] 카메라 프레임을 읽지 못했습니다.")
        break

    faces = []
    if show_face:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = face_landmarker.detect_for_video(mp_img, int(time.time() * 1000 - start_ms))
        faces = res.face_landmarks

    if MODEL_TYPE != "none" and frame_idx % PREDICT_EVERY == 0:
        if MODEL_TYPE == "torch":
            rgb = cv2.cvtColor(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / 255.0 - mean) / std
            x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            history.append(probs)
            avg = np.mean(history, axis=0)
            idx = int(avg.argmax())
            label_text = f"{CLASS_NAMES[idx]} {avg[idx]:.2f}"
        else:
            result = model(frame, verbose=False)[0]
            annotated = result.plot()

    show = annotated.copy() if (MODEL_TYPE == "yolo" and annotated is not None) else frame.copy()

    if show_face:
        draw_faces(show, faces)

    if MODEL_TYPE == "torch":
        cv2.putText(show, label_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now
    cv2.putText(show, f"FPS {fps:.1f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("webcam_check  (q: quit, s: save, f: face on/off)", show)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("f"):
        show_face = not show_face
    if key == ord("s"):
        name = f"{SAVE_DIR}/{int(time.time())}_{label_text.split(' ')[0]}.jpg"
        cv2.imwrite(name, frame)

    frame_idx += 1

cap.release()
face_landmarker.close()
cv2.destroyAllWindows()
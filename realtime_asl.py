import cv2
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("asl_model.h5")  # update with your model path

# Class labels for your dataset
classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
           'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
           'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# Settings
CONF_THRESHOLD = 0.8        # minimum confidence to accept
SMOOTH_FRAMES = 5           # frames to confirm gesture

recent_preds = deque(maxlen=SMOOTH_FRAMES)
last_char = ""
output_text = ""

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Region of interest (adjust these coordinates)
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI for model input (color)
    try:
        img = cv2.resize(roi, (64, 64))  # keep color (BGR)
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)   # batch, shape (1, 64, 64, 3)
    except:
        continue

    # Predict
    preds = model.predict(img, verbose=0)
    pred_idx = np.argmax(preds)
    confidence = preds[0][pred_idx]
    predicted_char = classes[pred_idx]

    # Smoothing and debouncing
    if confidence >= CONF_THRESHOLD:
        recent_preds.append(predicted_char)
        if len(recent_preds) == SMOOTH_FRAMES and recent_preds.count(predicted_char) > (SMOOTH_FRAMES // 2):
            if predicted_char != last_char:
                output_text += predicted_char.lower()
                last_char = predicted_char
    else:
        recent_preds.clear()
        last_char = ""

    # Show on screen
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f"Prediction: {predicted_char}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Text: {output_text}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Gesture Recognition", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()

import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("../asl_model.h5")
classes = np.load("../data/preprocessed_data.npz", allow_pickle=True)["classes"]

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret: break
    img = cv2.resize(frame, (64,64))
    img = img / 255.0
    pred = model.predict(np.expand_dims(img, axis=0))
    label = classes[np.argmax(pred)]

    cv2.putText(frame, f"Prediction: {label}", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("ASL Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

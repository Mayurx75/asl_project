import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(data_dir, img_size=64):
    X, y = [], []
    classes = sorted(os.listdir(data_dir))
    for idx, cls in enumerate(classes):
        cls_path = os.path.join(data_dir, cls)
        if os.path.isdir(cls_path):
            for file in os.listdir(cls_path):
                img = cv2.imread(os.path.join(cls_path, file))
                img = cv2.resize(img, (img_size, img_size))
                X.append(img)
                y.append(idx)
    return np.array(X), np.array(y), classes

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "..", "Data", "asl_alphabet_train", "asl_alphabet_train")
    save_path = os.path.join(base_dir, "..", "Data", "preprocessed_data.npz")
    X, y, classes = load_data(data_dir)
    np.savez(save_path, X=X, y=y, classes=classes)

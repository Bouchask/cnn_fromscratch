import os
import numpy as np
import pandas as pd
from PIL import Image

class DigitDataset:
    def __init__(self, path):
        self.X, self.y = self.load_data(path)

    def load_data(self, path):
        X, y = [], []

        for label in sorted(os.listdir(path)):
            label_path = os.path.join(path, label)
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = Image.open(img_path).convert("L")
                img = np.array(img) / 255.0
                X.append(img)
                y.append(int(label))

        X = np.array(X).reshape(-1, 1, 28, 28)
        y = np.array(y)

        return X, y

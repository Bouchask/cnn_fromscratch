import numpy as np

def cross_entropy(y_pred, y_true):
    return -np.mean(np.log(y_pred[range(len(y_true)), y_true] + 1e-9))

def accuracy(y_pred, y_true):
    return np.mean(np.argmax(y_pred, axis=1) == y_true)

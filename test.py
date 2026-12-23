from data_loader import DigitDataset
import numpy as np
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def get_batches(X, batch_size):
    n_samples = X.shape[0]
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        yield X[start:end]

def test():
    print("Loading test data...")
    test_data = DigitDataset("data/test")
    print(f"Test size: {test_data.X.shape}")

    print("Loading model...")
    # Only load a checkpoint you generated or trust: pickle can execute code.
    try:
        with open('cnn_model.ok', 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("Model file not found! Please run train.py first.")
        return

    print("Running evaluation...")
    preds = []
    # Batch processing to be safe
    for X_batch in get_batches(test_data.X, batch_size=256):
        _, probs = model.forward(X_batch)
        preds.append(np.argmax(probs, axis=1))
    
    preds = np.concatenate(preds)
    
    acc = accuracy_score(test_data.y, preds)
    print(f"Test Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(test_data.y, preds))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(test_data.y, preds))

if __name__ == "__main__":
    test()
from data_loader import DigitDataset
from model import CNNModel
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def cross_entropy_loss(probs, y_true):
    n_samples = y_true.shape[0]
    logp = -np.log(probs[np.arange(n_samples), y_true] + 1e-9)
    loss = np.sum(logp) / n_samples
    return loss

def delta_cross_entropy(probs, y_true):
    # Gradient of Cross Entropy + Softmax w.r.t logits
    # dL/dz = p - y
    n_samples = y_true.shape[0]
    grad = probs.copy()
    grad[np.arange(n_samples), y_true] -= 1
    grad = grad / n_samples
    return grad

def get_batches(X, y, batch_size, shuffle=True):
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)
    
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_idx = indices[start:end]
        yield X[batch_idx], y[batch_idx]

def train():
    print("Loading data...")
    train_data = DigitDataset("data/train")
    val_data = DigitDataset("data/val")
    
    print(f"Train size: {train_data.X.shape}")
    print(f"Val size: {val_data.X.shape}")

    model = CNNModel()
    lr = 0.01
    batch_size = 64
    epochs = 5
    
    train_losses = []
    val_accuracies = []

    print("Starting training...")
    for epoch in range(epochs):
        epoch_loss = 0
        batches = 0
        
        # Training Loop
        for X_batch, y_batch in get_batches(train_data.X, train_data.y, batch_size):
            # Forward
            logits, probs = model.forward(X_batch)
            loss = cross_entropy_loss(probs, y_batch)
            epoch_loss += loss
            batches += 1
            
            # Backward
            grad_logits = delta_cross_entropy(probs, y_batch)
            model.backward(grad_logits, lr)
            
        avg_loss = epoch_loss / batches
        train_losses.append(avg_loss)
        
        # Validation
        # Run in batches to avoid OOM if validation set is large, though 10k is fine.
        # But let's be safe.
        val_preds = []
        for X_val_batch, _ in get_batches(val_data.X, val_data.y, batch_size=256, shuffle=False):
            _, probs_val = model.forward(X_val_batch)
            val_preds.append(np.argmax(probs_val, axis=1))
            
        val_preds = np.concatenate(val_preds)
        val_acc = accuracy_score(val_data.y, val_preds) # using sklearn
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Final Report using Sklearn
    print("\nTraining Complete.")
    print("Generating Classification Report on Validation Set...")
    print(classification_report(val_data.y, val_preds))
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.title("Training Loss")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.title("Validation Accuracy")
    plt.legend()
    
    os.makedirs('result', exist_ok=True)
    plt.savefig('result/training_plot.png')
    print("Plot saved to result/training_plot.png")

    import pickle
    with open('cnn_model.ok', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved to cnn_model.ok")

if __name__ == "__main__":
    train()
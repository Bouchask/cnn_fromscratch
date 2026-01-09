import os
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from glob import glob
from tqdm import tqdm

# Config
SOURCE_DIR = 'mnist_png' # Using the source to be clean
DEST_DIR = 'data'
TEST_SIZE = 0.15 # 15% Test
VAL_SIZE = 0.15  # 15% Val (approx 30% total for eval)
# Remaining 70% for Train

def setup_dirs():
    for split in ['train', 'val', 'test']:
        for digit in range(10):
            os.makedirs(os.path.join(DEST_DIR, split, str(digit)), exist_ok=True)

def collect_files():
    # Collect all file paths and labels from source
    # mnist_png has 'training' and 'testing' folders. We'll merge them for a clean custom split
    all_files = []
    all_labels = []
    
    for split in ['training', 'testing']:
        path = os.path.join(SOURCE_DIR, split)
        for digit in range(10):
            digit_path = os.path.join(path, str(digit))
            files = glob(os.path.join(digit_path, '*.png'))
            all_files.extend(files)
            all_labels.extend([digit] * len(files))
            
    return np.array(all_files), np.array(all_labels)

def split_and_copy():
    print("Collecting files...")
    X, y = collect_files()
    print(f"Total images found: {len(X)}")
    
    # First split: Train vs (Val + Test)
    # We want Train to be roughly 70%. So Val+Test = 30%.
    # If we use 0.3 as test_size, we get 70% Train, 30% Temp.
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=(VAL_SIZE + TEST_SIZE), stratify=y, random_state=42)
    
    # Second split: Val vs Test
    # The Temp is 30% of total. We want Val and Test to be equal (15% each of total).
    # So we split Temp in half (0.5).
    rel_test_size = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=rel_test_size, stratify=y_temp, random_state=42)
    
    print(f"Split sizes: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    splits = {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }
    
    print("Copying files...")
    for split_name, (files, labels) in splits.items():
        for src_path, label in tqdm(zip(files, labels), total=len(files), desc=split_name):
            file_name = os.path.basename(src_path)
            # Create a unique name to avoid collisions if merging original train/test sets
            # e.g. training_0_123.png
            parent = os.path.basename(os.path.dirname(os.path.dirname(src_path))) # 'training' or 'testing'
            new_name = f"{parent}_{file_name}"
            
            dst_path = os.path.join(DEST_DIR, split_name, str(label), new_name)
            shutil.copy2(src_path, dst_path)

if __name__ == "__main__":
    setup_dirs()
    split_and_copy()

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "dataset/raw/XPQRS"
OUTPUT_PATH = "dataset/processed"

X, y = [], []

for label, file in enumerate(sorted(
    [f for f in os.listdir(DATASET_PATH) if f.endswith(".csv")]
)):
    data = pd.read_csv(
        os.path.join(DATASET_PATH, file), header=None
    )

    X.extend(data.values)
    y.extend([label] * len(data))

X = np.array(X, dtype=np.float32)
y = np.array(y)

# Split: 70% training, 15% validation, 15% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Add channel dimension for 1D CNN
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

os.makedirs(OUTPUT_PATH, exist_ok=True)

np.savez_compressed(
    os.path.join(OUTPUT_PATH, "pqd_dataset.npz"),
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test
)

print("Dataset prepared successfully!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Classes:", len(np.unique(y)))
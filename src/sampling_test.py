import numpy as np
import tensorflow as tf
from scipy.signal import resample

data = np.load("dataset/processed/pqd_dataset.npz")
X_test = data["X_test"]
y_test = data["y_test"]

model = tf.keras.models.load_model("models/pqd_cnn.keras")

for percentage in [100, 75, 50, 25]:
    if percentage == 100:
        reduced = X_test
    else:
        samples = int(100 * percentage / 100)
        reduced = resample(X_test, samples, axis=1)
        reduced = resample(reduced, 100, axis=1)

    accuracy = model.evaluate(reduced, y_test, verbose=0)[1]
    print(f"Sampling {percentage}%: {accuracy * 100:.2f}%")
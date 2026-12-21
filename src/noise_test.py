import numpy as np
import tensorflow as tf

data = np.load("dataset/processed/pqd_dataset.npz")
X_test = data["X_test"]
y_test = data["y_test"]

model = tf.keras.models.load_model("models/pqd_cnn.keras")

print("Clean accuracy:",
      model.evaluate(X_test, y_test, verbose=0)[1] * 100)

np.random.seed(42)

for snr in [30, 20, 10, 0]:
    noisy = np.empty_like(X_test)

    for i, signal in enumerate(X_test):
        power = np.mean(signal ** 2)
        noise_power = power / (10 ** (snr / 10))
        noise = np.random.normal(
            0, np.sqrt(noise_power), signal.shape
        )
        noisy[i] = signal + noise

    accuracy = model.evaluate(noisy, y_test, verbose=0)[1]
    print(f"SNR {snr} dB: {accuracy * 100:.2f}%")
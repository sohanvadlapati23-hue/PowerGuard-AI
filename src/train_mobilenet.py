
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

# Load the existing train/validation/test split
data = np.load("dataset/processed/pqd_dataset.npz")

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

# Convert 1D signals into spectrogram images
def make_spectrogram(signal, label):
    signal = tf.cast(signal, tf.float32)
    signal = tf.squeeze(signal)

    spec = tf.abs(
        tf.signal.stft(
            signal,
            frame_length=32,
            frame_step=8,
            fft_length=64
        )
    )

    spec = tf.math.log(spec + 1e-6)
    spec = spec[..., tf.newaxis]

    # Resize to MobileNetV2 input dimensions
    spec = tf.image.resize(spec, [96, 96])

    # Convert grayscale spectrogram to RGB
    spec = tf.image.grayscale_to_rgb(spec)

    # Apply MobileNetV2 preprocessing
    spec = preprocess_input(spec)

    return spec, label


# Create TensorFlow datasets
def create_dataset(X, y, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((X, y))

    if training:
        dataset = dataset.shuffle(5000)

    dataset = dataset.map(
        make_spectrogram,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(32).prefetch(tf.data.AUTOTUNE)


train_ds = create_dataset(X_train, y_train, training=True)
val_ds = create_dataset(X_val, y_val)
test_ds = create_dataset(X_test, y_test)

# Load pretrained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(96, 96, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# Build transfer-learning classifier
model = models.Sequential([
    layers.Input(shape=(96, 96, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(17, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# Evaluate on test dataset
loss, accuracy = model.evaluate(test_ds)
print(f"MobileNetV2 Test Accuracy: {accuracy * 100:.2f}%")

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/pqd_mobilenetv2.keras")

# Save accuracy and loss curves
os.makedirs("results/graphs", exist_ok=True)

plt.figure()
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("MobileNetV2 Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("results/graphs/mobilenet_accuracy.png")
plt.close()

plt.figure()
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("MobileNetV2 Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("results/graphs/mobilenet_loss.png")
plt.close()

# Generate classification report and confusion matrix
y_pred = np.argmax(model.predict(test_ds), axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap="viridis")
plt.title("MobileNetV2 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.colorbar()
plt.savefig("results/confusion_matrices/mobilenet_confusion_matrix.png")
plt.close()

print("MobileNetV2 results and graphs saved!")

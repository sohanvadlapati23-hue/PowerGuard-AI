import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Load dataset
data = np.load("dataset/processed/pqd_dataset.npz")

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

# Build 1D CNN
model = models.Sequential([
    layers.Input(shape=(100, 1)),

    layers.Conv1D(32, 3, activation="relu"),
    layers.MaxPooling1D(2),

    layers.Conv1D(64, 3, activation="relu"),
    layers.MaxPooling1D(2),

    layers.Conv1D(128, 3, activation="relu"),
    layers.GlobalAveragePooling1D(),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(17, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32
)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)

# Save model
model.save("models/pqd_cnn.keras")

print("Model saved successfully!")
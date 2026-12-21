import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

data = np.load("dataset/processed/pqd_dataset.npz")

X_test = data["X_test"]
y_test = data["y_test"]

model = tf.keras.models.load_model("models/pqd_cnn.keras")

predictions = np.argmax(model.predict(X_test), axis=1)

print(classification_report(y_test, predictions))

cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(xticks_rotation=90)
plt.tight_layout()
plt.savefig("results/confusion_matrices/confusion_matrix.png")
plt.show()
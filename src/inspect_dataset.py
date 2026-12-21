import os
import pandas as pd

DATASET_PATH = "dataset/raw/XPQRS"
print("Folder exists:", os.path.exists(DATASET_PATH))
print("Files found:", os.listdir(DATASET_PATH))

for file in os.listdir(DATASET_PATH):
    if file.endswith(".csv"):
        path = os.path.join(DATASET_PATH, file)
        data = pd.read_csv(path, header=None)
        print(file, ":", data.shape)
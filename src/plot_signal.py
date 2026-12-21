import pandas as pd
import matplotlib.pyplot as plt

classes = ["Pure_Sinusoidal", "Sag", "Swell"]

plt.figure(figsize=(10, 5))

for name in classes:
    data = pd.read_csv(
        f"dataset/raw/XPQRS/{name}.csv",
        header=None
    )
    plt.plot(data.iloc[0].values, label=name)

plt.title("Power Quality Disturbance Comparison")
plt.xlabel("Sample Number")
plt.ylabel("Amplitude")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
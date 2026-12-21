
import os
import pandas as pd
import matplotlib.pyplot as plt

# Model test accuracy results
results = {
    "Model": [
        "Custom 1D CNN",
        "CNN with Noise Augmentation",
        "MobileNetV2"
    ],
    "Test Accuracy (%)": [
        88.27,
        78.24,
        44.78
    ]
}

# Create comparison table
df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(df.to_string(index=False))

# Save comparison table
os.makedirs("results", exist_ok=True)
df.to_csv("results/model_comparison.csv", index=False)

# Create comparison graph
os.makedirs("results/graphs", exist_ok=True)

plt.figure(figsize=(9, 5))
bars = plt.bar(
    df["Model"],
    df["Test Accuracy (%)"]
)

plt.title("Comparison of Model Test Accuracy")
plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)

# Display accuracy above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("results/graphs/model_comparison.png")
plt.show()

print("\nComparison table and graph saved successfully!")

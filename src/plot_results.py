import matplotlib.pyplot as plt
import os

os.makedirs("results/graphs", exist_ok=True)

# Noise results
snr = [30, 20, 10, 0]
noise_accuracy = [40.59, 23.02, 15.37, 11.96]

plt.figure(figsize=(7, 5))
plt.plot(snr, noise_accuracy, marker="o")
plt.title("CNN Accuracy Under Different Noise Levels")
plt.xlabel("SNR (dB)")
plt.ylabel("Accuracy (%)")
plt.grid()
plt.savefig("results/graphs/noise_accuracy.png")
plt.show()

# Sampling results
sampling = [100, 75, 50, 25]
sampling_accuracy = [88.27, 86.39, 85.65, 66.82]

plt.figure(figsize=(7, 5))
plt.plot(sampling, sampling_accuracy, marker="o")
plt.title("CNN Accuracy Under Reduced Sampling")
plt.xlabel("Sampling Rate (%)")
plt.ylabel("Accuracy (%)")
plt.grid()
plt.savefig("results/graphs/sampling_accuracy.png")
plt.show()

print("Both graphs saved in results/graphs/")
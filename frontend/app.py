
import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import resample

st.set_page_config(page_title="PowerGuard AI", page_icon="⚡")

st.title("⚡ PowerGuard AI")
st.subheader("Power Quality Disturbance Recognition")

class_names = [
    "Flicker", "Flicker with Sag", "Flicker with Swell",
    "Harmonics", "Harmonics with Sag", "Harmonics with Swell",
    "Interruption", "Notch", "Oscillatory Transient",
    "Pure Sinusoidal", "Sag", "Sag with Harmonics",
    "Sag with Oscillatory Transient", "Swell",
    "Swell with Harmonics", "Swell with Oscillatory Transient",
    "Transient"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/pqd_cnn.keras")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing 100 signal samples",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        original = pd.read_csv(
            uploaded_file, header=None
        ).values.flatten().astype(np.float32)

        if len(original) != 100:
            st.error("Please upload exactly 100 samples.")
        else:
            st.sidebar.header("Experiment Controls")

            snr = st.sidebar.selectbox(
                "Noise Level (SNR)",
                ["Clean", "30 dB", "20 dB", "10 dB", "0 dB"]
            )

            sampling = st.sidebar.selectbox(
                "Sampling Rate",
                [100, 75, 50, 25]
            )

            signal = original.copy()

            if snr != "Clean":
                snr_value = int(snr.split()[0])
                power = np.mean(signal ** 2)
                noise_power = power / (10 ** (snr_value / 10))
                noise = np.random.normal(
                    0, np.sqrt(noise_power), signal.shape
                )
                signal = signal + noise

            if sampling != 100:
                reduced_samples = int(sampling)
                signal = resample(signal, reduced_samples)
                signal = resample(signal, 100)

            model = load_model()
            model_input = signal.reshape(1, 100, 1)

            prediction = model.predict(model_input, verbose=0)[0]
            predicted_class = np.argmax(prediction)

            st.success("Prediction completed!")

            st.metric(
                "Predicted Disturbance",
                class_names[predicted_class]
            )

            st.metric(
                "Prediction Confidence",
                f"{prediction[predicted_class] * 100:.2f}%"
            )

            st.subheader("Input Signal Waveform")

            fig, ax = plt.subplots()
            ax.plot(signal)
            ax.set_xlabel("Sample Number")
            ax.set_ylabel("Amplitude")
            ax.set_title("Power Quality Signal")
            ax.grid()
            st.pyplot(fig)

            st.subheader("Class Probabilities")

            st.bar_chart({
                class_names[i]: float(prediction[i])
                for i in range(len(class_names))
            })

            st.caption(
                "This is an individual-signal prediction demo. "
                "It does not calculate dataset-level accuracy."
            )

    except Exception as e:
        st.error(f"Error: {e}")

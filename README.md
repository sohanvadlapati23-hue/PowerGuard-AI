
# PowerGuard AI
### Power Quality Disturbance Recognition Under Noise and Reduced Sampling

## Project Overview
PowerGuard AI is a machine learning project that identifies power-quality disturbances using a 1D Convolutional Neural Network (CNN).

The project investigates how noise and reduced sampling affect classification performance.

## Dataset
- Dataset: SEED_PQD_v1
- Source: https://zenodo.org/records/11843312
- Number of classes: 17
- Signals per class: 1000
- Samples per signal: 100

## Technologies Used
- Python 3.11
- TensorFlow / Keras
- NumPy and Pandas
- SciPy
- Matplotlib
- Scikit-learn
- Streamlit

## Model
A 1D CNN was developed using convolutional, pooling, dropout and dense layers.

## Results
- Test accuracy: 88.27%
- Individual prediction confidence: varies by input signal.

### Noise Experiment
| SNR | Accuracy |
|---|---:|
| Clean | 88.27% |
| 30 dB | 40.59% |
| 20 dB | 23.02% |
| 10 dB | 15.37% |
| 0 dB | 11.96% |

### Reduced Sampling Experiment
| Sampling Rate | Accuracy |
|---|---:|
| 100% | 88.27% |
| 75% | 86.39% |
| 50% | 85.65% |
| 25% | 66.82% |

## Front End
A Streamlit interface allows users to:
- Upload a 100-sample CSV signal.
- Predict its disturbance class.
- View prediction confidence.
- Visualize the waveform.
- Experiment with noise and sampling settings.

## How to Run
```bash
pip install -r requirements.txt
python -m streamlit run frontend/app.py
```

## Project Structure
- `dataset/` – Raw and processed datasets
- `src/` – Training and evaluation scripts
- `models/` – Trained CNN model
- `results/` – Graphs and confusion matrices
- `frontend/` – Streamlit application

## Authors
- Sohan Vadlapati
- Hrishikesh

## License
MIT License

## Publication
DOI: https://doi.org/10.5281/zenodo.25502917


## Additional Experiments

### 1. Data Augmentation
Gaussian noise augmentation was applied during CNN training.

- Original CNN accuracy: 88.27%
- Augmented CNN accuracy: 78.24%

### 2. Transfer Learning
MobileNetV2 pretrained on ImageNet was tested using spectrogram representations of the power-quality signals.

- MobileNetV2 test accuracy: 44.78%

### 3. Model Comparison

| Model | Test Accuracy |
|---|---:|
| Custom 1D CNN | 88.27% |
| CNN with Noise Augmentation | 78.24% |
| MobileNetV2 | 44.78% |

The custom 1D CNN achieved the highest test accuracy.

### Additional Figures
- `results/graphs/accuracy_curve.png`
- `results/graphs/loss_curve.png`
- `results/graphs/mobilenet_accuracy.png`
- `results/graphs/mobilenet_loss.png`
- `results/graphs/model_comparison.png`
- `results/confusion_matrices/mobilenet_confusion_matrix.png`

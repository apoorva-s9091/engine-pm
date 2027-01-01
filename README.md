# ✈️ Engine Remaining Useful Life Prediction

**How many more cycles can a jet engine run before it fails?** This project answers that from the last 30 sensor readings, using an LSTM trained on NASA's simulated C-MAPSS data (FD001).

![Python](https://img.shields.io/badge/Python-3.12-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

## Results

| Model | Validation RMSE | Test RMSE | Test MAE |
| --- | --- | --- | --- |
| Random Forest (baseline) | 16.48 | 16.69 | 11.88 |
| **LSTM** | **11.82** | **13.68** | **9.94** |

The LSTM's test RMSE is **18% lower** than the baseline's. Errors are in cycles, with the target capped at 125.

## How it works

### Model architecture

<p align="center">
  <img src="images/architecture.png" alt="LSTM model layers viewed in Netron" width="220">
</p>

- **Data:** 7 flat sensors removed, min-max scaling, and a train/validation split by engine to prevent leakage.
- **Model:** LSTM(64) → LSTM(32) → Dense(16, ReLU) → 1 output, with 0.2 dropout and early stopping (33,185 parameters).
- **Baseline:** Random Forest on the last value, mean, spread and change of each sensor.

## Live training visualization

Neuron activations, signal flow and loss curves, updated after every epoch.

![Network during training](images/network.png)

## Quick start (Windows)

```bash
git clone https://github.com/apoorva-s9091/engine-pm.git
cd engine-pm
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Download the [C-MAPSS dataset](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) and put the `CMaps` folder in the project root.

The trained LSTM is included, so you only need to prepare the data before starting the app:

```bash
python src/data_preparation.py
python -m uvicorn api.main:app
```

In a second terminal:

```bash
python -m streamlit run app/dashboard.py
```

## Train from scratch

```bash
python src/train_baseline.py
python src/train_lstm_tf.py          # add --viz for the live view
python src/evaluate.py
```

## API

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health` | Status, required sensors and window size |
| POST | `/predict` | Remaining cycles from an engine's recent readings |

Interactive docs: `http://127.0.0.1:8000/docs`. Example client: `python api/try_api.py`.

## Project structure

```
api/             FastAPI service
app/             Streamlit dashboard
artifacts/       trained model and preprocessing
documentation/   project report
images/          screenshots
src/             data, training and evaluation scripts
```

## Limitations and next steps

- Only FD001 (simulated data) is covered, with one data split and one seed.
- Dashboard thresholds (30 and 80 cycles) are illustrative, not an engineering standard.
- Planned: automated tests and a hosted demo.

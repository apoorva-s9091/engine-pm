# Engine Remaining Useful Life Prediction

Predicts how many cycles a turbofan engine has left before failure, using an LSTM on its last 30 sensor readings (NASA C-MAPSS, FD001).

## Results

| Model | Validation RMSE | Test RMSE | Test MAE |
| --- | --- | --- | --- |
| Random Forest | 16.48 | 16.69 | 11.88 |
| LSTM | 11.82 | **13.68** | **9.94** |

Errors are in cycles. The target is capped at 125.

## Features

- Data preparation with an engine-wise train/validation split
- Random Forest baseline and TensorFlow LSTM
- Live neuron visualization during training (`--viz`)
- FastAPI prediction service and Streamlit dashboard

## Setup (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Download the [C-MAPSS dataset](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) and put the `CMaps` folder in the project root.

## Run

```bash
python src/data_preparation.py
python src/train_baseline.py
python src/train_lstm_tf.py
python src/evaluate.py
```

Then start the API and, in a second terminal, the dashboard:

```bash
python -m uvicorn api.main:app
python -m streamlit run app/dashboard.py
```

## Live training visualization
![Network during training](images/network.png)

## Limitations

- Only the FD001 subset of simulated data is covered.
- Results come from one data split and one seed.
- Dashboard status thresholds (30 and 80 cycles) are illustrative.

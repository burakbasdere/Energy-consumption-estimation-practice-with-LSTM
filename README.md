# Household Power Consumption LSTM

This project prepares household electricity-consumption data, trains an LSTM model, evaluates it, and creates a recursive 24-hour forecast.

## Pipeline

Run the scripts from the project root (`D:\LSTM`) in this order:

| Script | Purpose | Main outputs |
| --- | --- | --- |
| `lstm/Scripts/01.py` | Reads the raw semicolon-separated data and resamples `Global_active_power` to hourly averages. | `df_hourly_csv` |
| `lstm/Scripts/02.py` | Scales the hourly series and creates 24-hour sliding windows with an 80/20 chronological split. | `scaler.save`, `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy` |
| `lstm/Scripts/03.py` | Trains a single-layer LSTM and plots the first 200 test predictions. | `lstm_model01.h5` |
| `lstm/Scripts/04.py` | Evaluates a saved model with MAE and RMSE and plots predictions in the original scale. | Printed metrics and plot |
| `lstm/Scripts/05.py` | Generates a recursive 24-hour forecast and compares it with the final recorded 24 hours. | Forecast plot |

## Requirements

- Python 3.11 or later
- TensorFlow/Keras
- NumPy
- pandas
- scikit-learn
- joblib
- matplotlib

Install the dependencies with:

```powershell
python -m pip install -r requirements.txt
```

## Usage

Place `household_power_consumption.txt` in the project root, then run:

```powershell
python .\lstm\Scripts\01.py
python .\lstm\Scripts\02.py
python .\lstm\Scripts\03.py
```

The evaluation and forecasting scripts load `lstm_model.h5`. Since `03.py` saves the newly trained model as `lstm_model01.h5`, copy or rename it before running the final two steps:

```powershell
Copy-Item .\lstm_model01.h5 .\lstm_model.h5
python .\lstm\Scripts\04.py
python .\lstm\Scripts\05.py
```

The scripts currently use absolute `D:\LSTM` paths for the raw input, model, scaler, and hourly data. Change those paths if the project is moved elsewhere. The plotting calls open graphical windows; use the Docker setup for a non-interactive environment.

## Docker

Build and run the included evaluation container with:

```powershell
docker compose up --build
```

## Data

The project uses the UCI Individual Household Electric Power Consumption dataset. Large raw data, generated arrays, trained models, and the local virtual environment are intentionally excluded from Git by `.gitignore`.
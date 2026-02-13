import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import os

DATA_PATH = r"C:\Crypto_project\data"
RESULTS_PATH = r"C:\Crypto_project\results"
os.makedirs(RESULTS_PATH, exist_ok=True)

files = [f for f in os.listdir(DATA_PATH) if f.endswith("_clean.csv")]

for file in files:
    coin = file.replace("_clean.csv", "")
    print(f"Running SARIMA for {coin}...")

    df = pd.read_csv(os.path.join(DATA_PATH, file))
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')

    model = SARIMAX(df['Close'], order=(1,1,1), seasonal_order=(1,1,1,7))
    result = model.fit(disp=False)

    forecast = result.get_forecast(steps=30)
    forecast_df = forecast.predicted_mean.reset_index()
    forecast_df.columns = ['Date', 'Forecast']

    out_file = os.path.join(RESULTS_PATH, f"{coin}_sarima_forecast.csv")
    forecast_df.to_csv(out_file, index=False)

print("SARIMA forecasts done.")

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

coins = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD",
    "XRP-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "MATIC-USD",
    "LINK-USD", "LTC-USD", "TRX-USD"
]

models = ["arima", "sarima", "prophet", "lstm"]

results = []

for coin in coins:
    actual = pd.read_csv(f"../data/{coin}_clean.csv").tail(30)['Close'].values

    for model in models:
        forecast_file = f"../results/{coin}_{model}_forecast.csv"
        pred = pd.read_csv(forecast_file).iloc[:30, 1].values

        mae = mean_absolute_error(actual, pred)
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mape = np.mean(np.abs((actual - pred) / actual)) * 100

        results.append([coin, model.upper(), mae, rmse, mape])

df_results = pd.DataFrame(results, columns=["Coin", "Model", "MAE", "RMSE", "MAPE"])
df_results.to_csv("../results/model_performance.csv", index=False)

print("\nSaved: results/model_performance.csv\n")
print(df_results)

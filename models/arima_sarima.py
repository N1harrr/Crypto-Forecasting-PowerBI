import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

coins = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD",
    "XRP-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "MATIC-USD",
    "LINK-USD", "LTC-USD", "TRX-USD"
]

for coin in coins:
    print(f"\nRunning ARIMA/SARIMA for {coin}")

    df = pd.read_csv(f"../data/{coin}_clean.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)

    y = df['Close']

    # ----- from here  ARIMA -----
    arima_model = ARIMA(y, order=(5,1,0))
    arima_fit = arima_model.fit()
    arima_forecast = arima_fit.forecast(steps=30)

    arima_df = arima_forecast.reset_index()
    arima_df.columns = ['Date', 'ARIMA_Forecast']
    arima_df.to_csv(f"../results/{coin}_arima_forecast.csv", index=False)
    print(f"Saved ARIMA forecast: {coin}_arima_forecast.csv")

    # -----  fm here SARIMA -----
    sarima_model = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,7))
    sarima_fit = sarima_model.fit(disp=False)
    sarima_forecast = sarima_fit.forecast(steps=30)

    sarima_df = sarima_forecast.reset_index()
    sarima_df.columns = ['Date', 'SARIMA_Forecast']
    sarima_df.to_csv(f"../results/{coin}_sarima_forecast.csv", index=False)
    print(f"Saved SARIMA forecast: {coin}_sarima_forecast.csv")

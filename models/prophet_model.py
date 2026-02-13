import pandas as pd
from prophet import Prophet

coins = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD",
    "XRP-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "MATIC-USD",
    "LINK-USD", "LTC-USD", "TRX-USD"
]

for coin in coins:
    print(f"\nRunning Prophet for {coin}")

    df = pd.read_csv(f"../data/{coin}_clean.csv")
    df['Date'] = pd.to_datetime(df['Date'])

    # Prophet needs columns: ds (date), y (value)
    prophet_df = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})

    model = Prophet(daily_seasonality=True)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    result = forecast[['ds', 'yhat']].tail(30)
    result.columns = ['Date', 'Prophet_Forecast']

    result.to_csv(f"../results/{coin}_prophet_forecast.csv", index=False)
    print(f"Saved Prophet forecast: {coin}_prophet_forecast.csv")

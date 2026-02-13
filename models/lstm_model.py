import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

coins = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD",
    "XRP-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "MATIC-USD",
    "LINK-USD", "LTC-USD", "TRX-USD"
]

def create_sequences(data, seq_len=60):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

for coin in coins:
    print(f"\nRunning LSTM for {coin}")

    df = pd.read_csv(f"../data/{coin}_clean.csv")
    df['Date'] = pd.to_datetime(df['Date'])

    close_prices = df[['Close']].values

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    X, y = create_sequences(scaled, 60)

    # reshape for LSTM: (samples, timesteps, features)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(60, 1)),
        LSTM(50),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

    # Forecast next 30 days
    last_seq = scaled[-60:]
    forecasts = []

    for _ in range(30):
        pred = model.predict(last_seq.reshape(1, 60, 1), verbose=0)
        forecasts.append(pred[0, 0])
        last_seq = np.vstack([last_seq[1:], pred])

    forecast_values = scaler.inverse_transform(np.array(forecasts).reshape(-1, 1))

    future_dates = pd.date_range(start=df['Date'].iloc[-1] + pd.Timedelta(days=1),
                                  periods=30, freq='D')

    result = pd.DataFrame({
        "Date": future_dates,
        "LSTM_Forecast": forecast_values.flatten()
    })

    result.to_csv(f"../results/{coin}_lstm_forecast.csv", index=False)
    print(f"Saved LSTM forecast: {coin}_lstm_forecast.csv")

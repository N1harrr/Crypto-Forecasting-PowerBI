import pandas as pd

coins = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD",
    "XRP-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "MATIC-USD",
    "LINK-USD", "LTC-USD", "TRX-USD"
]

for coin in coins:
    print(f"\nCleaning {coin} data...")

    df = pd.read_csv(f"../data/{coin}_raw.csv")

    
    if 'Date' not in df.columns:
        df.rename(columns={df.columns[0]: 'Date'}, inplace=True)

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Removing the  duplicates & null value s
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

  
    df['Daily_Return'] = df['Close'].pct_change()
    df['MA_7'] = df['Close'].rolling(window=7).mean()
    df['MA_14'] = df['Close'].rolling(window=14).mean()

    df.dropna(inplace=True)

    df.to_csv(f"../data/{coin}_clean.csv", index=False)
    print(f"Saved: ../data/{coin}_clean.csv")


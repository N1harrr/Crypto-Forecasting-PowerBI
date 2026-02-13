import yfinance as yf

coins = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "ADA-USD",
    "XRP-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "MATIC-USD",
    "LINK-USD", "LTC-USD", "TRX-USD"
]

for coin in coins:
    print(f"Downloading {coin} data...")
    df = yf.download(coin, start="2019-01-01")
    df.to_csv(f"../data/{coin}_raw.csv")
    print(f"Saved: ../data/{coin}_raw.csv")

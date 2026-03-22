import pandas as pd
import os
import yfinance as yf
from datetime import datetime, timedelta
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "GC=F"]
def update_daily(k = 0):
    today = (datetime.now() + timedelta(days=-k)).strftime("%Y-%m-%d")
    tomorrow = (datetime.now() + timedelta(days=-k+1)).strftime("%Y-%m-%d")
    #print(today, tomorrow)
    datas = [yf.download(ticker, start=today, end=tomorrow, interval="15m") for ticker in tickers]
    for i in range(len(datas)):
        datas[i].columns = datas[i].columns.droplevel(1)
    #[print(data) for data in datas]
    print(today)
    for i in range(len(datas)):
        if datas[i].empty:
            print(f"No data for {tickers[i]} on {today}")
            continue
        print(f"Saving data for {tickers[i]} on {today}")
        datas[i].to_csv(f"stocks_15m//{tickers[i]}//{today}.csv")

def update_weekly():
    for ticker in tickers:
        files = sorted(os.listdir(f"stocks_15m//{ticker}"))
        main_file = files[-1]
        files = files[:-1]
        main_data = pd.read_csv(f"stocks_15m//{ticker}//{main_file}")
        main_data = main_data.set_index("Datetime")
        for file in files:
            data = pd.read_csv(f"stocks_15m//{ticker}//{file}")
            data = data.set_index("Datetime")
            main_data = pd.concat([main_data, data])
        main_data = main_data[~main_data.index.duplicated(keep='first')]
        main_data.to_csv(f"stocks_15m//{ticker}//FULL.csv")
        print(ticker, "updated")

update_daily()
update_weekly()

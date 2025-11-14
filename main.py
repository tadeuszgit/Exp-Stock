import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import matplotlib.pyplot as plt

dane = yf.download("AAPL", start="2020-01-01", end="2025-01-01", interval="1d")
dane = pd.DataFrame(dane)
dane.columns = dane.columns.droplevel(1)

dane['log_return'] = np.log(dane['Close']).diff().shift(-1).fillna(0)
dane['cum_return'] = dane['log_return'].shift(1).cumsum()
print(dane.head())
def Donchian_Channel(data, period):
    data['highest'] = data['Close'].rolling(period).max().shift(1)
    data['lowest'] = data['Close'].rolling(period).min().shift(1)
    data['signal'] = np.nan
    data.loc[data['Close'] > data['highest'], 'signal'] = 1
    data.loc[data['Close'] < data['lowest'], 'signal'] = 0
    data['signal'] = data['signal'].ffill()

def signal_returns(data, fee=0.001):
    data['strategy_returns'] = data['log_return'] * data['signal'].shift(1)
    position_changes = data['signal'].diff().abs()
    data['strategy_returns'] -= position_changes * fee
    data['equity_curve'] = data['strategy_returns'].cumsum()
    if data['strategy_returns'].sum() > 2.7:
        plt.plot(data['equity_curve'] - data['cum_return'])
        return True

def performance_metrics(data):
    r = data['strategy_returns'].fillna(0)
    profit_factor = r[r > 0].sum() / r[r < 0].abs().sum()
    sharpe_ratio = r.mean() / r.std() * np.sqrt(252)
    sortinno_ratio = r.mean() / r[r < 0].std() * np.sqrt(252)

    Trade_Returns = []
    Holding = []
    Returns = 0
    Days = 0
    for i in range(len(data)):
        
        if r.iloc[i] != 0:
            Returns += r.iloc[i]
            Days += 1
            i += 1
        else:
            if Days > 0:
                Trade_Returns.append(Returns)
                Holding.append(Days)
                Days = 0
                Returns = 0
    Average_Holding = np.mean(Holding)
    Average_Trade_Return = np.exp(np.mean(Trade_Returns)) * 100 - 100
    Largest_Win = np.exp(np.max(Trade_Returns)) * 100 - 100
    Largest_Loss = np.exp(np.min(Trade_Returns)) * 100 - 100
    Average_Winner = np.exp(np.mean(np.array(Trade_Returns)[np.array(Trade_Returns) > 0])) * 100 - 100
    Average_Loser = np.exp(np.mean(np.array(Trade_Returns)[np.array(Trade_Returns) < 0])) * 100 - 100
    Average_Holding_Winner = np.mean(np.array(Holding)[np.array(Trade_Returns) > 0])
    Average_Holding_Loser = np.mean(np.array(Holding)[np.array(Trade_Returns) < 0])
    Consecutive_Wins = 0
    Consecutive_Losses = 0
    Wins = 0
    Losses = 0
    for trade in Trade_Returns:
        if trade > 0:
            Wins += 1
            if Losses > Consecutive_Losses:
                Consecutive_Losses = Losses
            Losses = 0
        else:
            Losses += 1
            if Wins > Consecutive_Wins:
                Consecutive_Wins = Wins
            Wins = 0
    return {
        'Period': 0,
        'profit': float(profit_factor),
        'Sharpe': float(sharpe_ratio),
        'sortinno': float(sortinno_ratio),
        'Avg_Holding': float(Average_Holding),
        'Avg_Trade_Return': float(Average_Trade_Return),
        'Largest_Win': float(Largest_Win),
        'Largest_Loss': float(Largest_Loss),
        'Avg_Winner': float(Average_Winner),
        'Avg_Loser': float(Average_Loser),
        'Avg_Holding_Winner': float(Average_Holding_Winner),
        'Avg_Holding_Loser': float(Average_Holding_Loser),
        'Consecutive_Wins': int(Consecutive_Wins),
        'Consecutive_Losses': int(Consecutive_Losses),
        'Trades': int(len(Trade_Returns))
    }
for period in range(2,100):
    Donchian_Channel(dane, period=period)
    signal_returns(dane)
    metrics = performance_metrics(dane)
    metrics['Period'] = period
    print(metrics)
print(dane['log_return'].sum())
plt.show()
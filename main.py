import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

dane = pd.read_csv("stocks_15m//AAPL//FULL.csv")
dane = dane.set_index("Datetime")
dane['log_price'] = np.log(dane['Close'])
dane['log_price'] = dane['log_price'] - dane['log_price'].iloc[0]
dane['log_return'] = dane['log_price'].diff().shift(-1).fillna(0)
dane['cum_return'] = dane['log_return'].abs().shift(1).cumsum()
plt.plot(dane['log_price'])
plt.plot(dane['cum_return'])

plt.show()
dsdfd
dane = yf.download("AAPL", start="2010-01-01", end="2025-11-01", interval="1d")
dane = pd.DataFrame(dane)
dane.columns = dane.columns.droplevel(1)

dane['log_return'] = np.log(dane['Close']).diff().shift(-1).fillna(0)
dane['cum_return'] = dane['log_return'].shift(1).cumsum()
print(dane)

def Predict(data, period):
    LAMBDA = 1000
    dane = []
    for i in range(100):
        dane.append(np.array(data['log_return'].shift(-i - 1).fillna(0)))
    for i in range(period):
        dane.append(np.array(data['log_return'].shift(i).fillna(0)))
    dane = np.array(dane).T
    dane = np.hstack((np.ones((dane.shape[0], 1)), dane))
    mat = dane[:-360, :-period].T @ dane[:-360, :]
    A = mat[:,:-period]
    A += LAMBDA * np.eye(A.shape[0]) * dane[:-360, :-period].std(axis=0, keepdims=True) ** 2
    b = mat[:, -period:]
    x = np.linalg.solve(A, b)
    lol = dane[:, :-period] @ x
    print(lol)
    for i in range(period):
        data[f'pre_{i+1}'] = lol[:, -period+i]

def Flow_Chart(data, period, treshold):
    Predict(data, period)
    data['signal'] = np.nan
    data['wins'] = data.filter(like='pre_').mean(axis=1)
    data.loc[data['wins'] > treshold, 'signal'] = 1
    data.loc[data['wins'] < treshold, 'signal'] = 0

def Donchian_Channel(data, period):
    data['highest'] = data['Close'].rolling(period).max().shift(1)
    data['lowest'] = data['Close'].rolling(period).min().shift(1)
    data['signal'] = np.nan
    data.loc[data['Close'] > data['highest'], 'signal'] = 1
    data.loc[data['Close'] < data['lowest'], 'signal'] = 0
    data['signal'] = data['signal'].ffill().fillna(0)

def signal_returns(data, fee=0.001):
    data['strategy_returns'] = data['log_return'] * data['signal']
    position_changes = data['signal'].diff().abs()
    data['strategy_returns'] -= position_changes * fee
    data['equity_curve'] = data['strategy_returns'].cumsum()
    if data['strategy_returns'].sum() is not None:
        plt.plot(data['equity_curve'] - data['cum_return'])
        plt.plot(data['equity_curve'])
        plt.plot(data['cum_return'])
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
#for period in range(2,100):
#    Donchian_Channel(dane, period=period)
#    if signal_returns(dane):
#        metrics = performance_metrics(dane)
#        metrics['Period'] = period
#        print(metrics)
#print(dane['log_return'].sum())
Flow_Chart(dane, period=20, treshold=0.00)
print(dane)
signal_returns(dane)
metrics = performance_metrics(dane)
print(metrics)
plt.show()
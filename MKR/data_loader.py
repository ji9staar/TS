import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


# Завантаження індексу S&P 500 і усереднення за 30 хвилин
def load(filename='data/sp500_2017.csv', freq='30min'):
    d = pd.read_csv(filename, parse_dates=['Дата'])
    ts = d.set_index('Дата')['SP500'].resample(freq).mean().dropna()
    print(f"S&P 500: {ts.index[0]} - {ts.index[-1]}, хвилинних вимірів = {len(d)}, "
          f"30-хвилинних значень = {len(ts)}")
    return ts


# Характеристики ряду
def properties(y):
    d = np.diff(y)
    print("\n--- Властивості ряду ---")
    print(f"середнє = {y.mean():.2f}, СКВ = {y.std():.2f}, мін = {y.min():.2f}, макс = {y.max():.2f}")
    print(f"зміна за весь період = {y[-1] - y[0]:+.2f} ({(y[-1] / y[0] - 1) * 100:+.2f} %)")
    print(f"СКВ змін за 30 хв = {d.std():.3f}, автокореляція змін (лаг 1) = {np.corrcoef(d[:-1], d[1:])[0, 1]:.3f}")
    print(f"ADF p-value: рівні = {adfuller(y)[1]:.4f}, різниці = {adfuller(d)[1]:.4f}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller


# 1. Завантаження добових даних метеостанції Jena (агреговані з 10-хвилинних вимірів 2009-2016)
def load(filename, column='T (degC)'):
    d = pd.read_csv(filename, parse_dates=['date'], index_col='date')
    ts = d.loc[:'2016-12-31', column]
    print(f"Середньодобова температура повітря (Jena): {ts.index[0].date()} - {ts.index[-1].date()}, днів: {len(ts)}")
    return ts


# 2. Дослідження властивостей і декомпозиція
def explore(ts, train_end):
    train = ts[:train_end]
    print(f"\n--- Властивості (інтервал спостереження {train.index[0].year}-{train.index[-1].year}) ---")
    print(f"середнє = {train.mean():.2f} °C, СКВ = {train.std():.2f} °C, мін = {train.min():.2f}, макс = {train.max():.2f}")
    print(f"ADF p-value = {adfuller(train)[1]:.4f}")
    lag1 = np.corrcoef(train.values[:-1], train.values[1:])[0, 1]
    lag365 = np.corrcoef(train.values[:-365], train.values[365:])[0, 1]
    print(f"автокореляція: лаг 1 день = {lag1:.3f}, лаг 365 днів = {lag365:.3f}")
    res = seasonal_decompose(train, model='additive', period=365, extrapolate_trend='freq')
    fs = 1 - np.var(res.resid) / np.var(res.seasonal + res.resid)
    print(f"адитивна декомпозиція (період 365): сила сезонності = {fs:.3f}, амплітуда сезонної складової = "
          f"{res.seasonal.max() - res.seasonal.min():.1f} °C, СКВ залишків = {res.resid.std():.2f} °C")
    print(f"зміна тренду за інтервал спостереження = {res.trend.iloc[-1] - res.trend.iloc[0]:+.2f} °C")
    fig = res.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle('Адитивна декомпозиція середньодобової температури (інтервал спостереження)')
    fig.tight_layout()
    return res


# 3. Препроцесінг: масштабування та формування вікон
class Scaler:
    def fit(self, x):
        self.mu, self.sd = x.mean(), x.std()
        return self

    def transform(self, x):
        return (x - self.mu) / self.sd

    def inverse(self, x):
        return x * self.sd + self.mu


def calendar(index):
    doy = 2 * np.pi * index.dayofyear.values / 365.25
    return np.column_stack([np.sin(doy), np.cos(doy)])


def make_windows(z, cal, window, use_calendar):
    X, y = [], []
    for i in range(window, len(z)):
        feats = z[i - window:i, None]
        if use_calendar:
            feats = np.hstack([feats, cal[i - window + 1:i + 1]])
        X.append(feats)
        y.append(z[i])
    return np.array(X, dtype='float32'), np.array(y, dtype='float32')

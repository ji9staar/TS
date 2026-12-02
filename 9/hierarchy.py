import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# 1. Структура ієрархії: матриця підсумовування S (усі вузли = S x нижній рівень)
class Hierarchy:
    def __init__(self, bottom):
        self.bottom_cols = list(bottom.columns)
        nb = len(self.bottom_cols)
        self.three_levels = isinstance(self.bottom_cols[0], tuple)
        if self.three_levels:
            self.regions = sorted({r for r, _ in self.bottom_cols})
            self.nodes = ['Україна'] + self.regions + self.bottom_cols
            S = [np.ones(nb)]
            for r in self.regions:
                S.append(np.array([1.0 if c[0] == r else 0.0 for c in self.bottom_cols]))
            S += list(np.eye(nb))
            self.levels = {'Україна': [0], 'Регіони': list(range(1, 1 + len(self.regions))),
                           'Нижній рівень': list(range(1 + len(self.regions), len(self.nodes)))}
        else:
            self.regions = self.bottom_cols
            self.nodes = ['Україна'] + self.regions
            S = [np.ones(nb)] + list(np.eye(nb))
            self.levels = {'Україна': [0], 'Регіони': list(range(1, 1 + nb))}
        self.S = np.array(S)
        self.bottom_idx = list(range(len(self.nodes) - nb, len(self.nodes)))

    def all_series(self, bottom):
        return pd.DataFrame(bottom.values @ self.S.T, index=bottom.index, columns=self.nodes)


# 2. Базова модель для кожного вузла: Хольт зі згасаючим трендом
def base_forecast(y, h):
    y = np.asarray(y, dtype=float)
    if y.std() == 0:
        return np.full(h, y[-1])
    m = ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated').fit()
    return np.maximum(m.forecast(h), 0)


def base_all(Y, h):
    return np.column_stack([base_forecast(Y[c], h) for c in Y.columns])


# 3. Методи ієрархічного прогнозування (результат – прогнози всіх вузлів, узгоджені з ієрархією)
def bottom_up(H, base):
    return base[:, H.bottom_idx] @ H.S.T


def proportions(H, Y, last=5):
    return Y.iloc[-last:, H.bottom_idx].sum().values / Y.iloc[-last:, 0].sum()


def top_down(H, Y, base, last=5):
    p = proportions(H, Y, last)
    return np.outer(base[:, 0], p) @ H.S.T


def middle_out(H, Y, base, last=5):
    reg_idx = H.levels['Регіони']
    reg_fc = base[:, reg_idx]
    bottom = np.zeros((base.shape[0], len(H.bottom_cols)))
    hist = Y.iloc[-last:]
    for j, r in enumerate(H.regions):
        cols = [k for k, c in enumerate(H.bottom_cols) if c[0] == r]
        tot = hist.iloc[:, reg_idx[j]].sum()
        for k in cols:
            share = hist.iloc[:, H.bottom_idx[k]].sum() / tot if tot > 0 else 1 / len(cols)
            bottom[:, k] = reg_fc[:, j] * share
    return bottom @ H.S.T


def reconcile(H, base, method='OLS'):
    S = H.S
    if method == 'OLS':
        W = np.eye(S.shape[0])
    else:
        W = np.diag(S.sum(axis=1))
    Wi = np.linalg.inv(W)
    P = np.linalg.inv(S.T @ Wi @ S) @ S.T @ Wi
    return np.maximum(base @ P.T, 0) @ S.T


METHODS = {
    'Bottom-up': lambda H, Y, b: bottom_up(H, b),
    'Top-down': lambda H, Y, b: top_down(H, Y, b),
    'Middle-out': lambda H, Y, b: middle_out(H, Y, b),
    'Reconciliation (OLS)': lambda H, Y, b: reconcile(H, b, 'OLS'),
    'Reconciliation (WLS)': lambda H, Y, b: reconcile(H, b, 'WLS'),
}


# 4. Оцінка точності за рівнями ієрархії
def mape_by_level(H, real, fc):
    res = {}
    for lvl, idx in H.levels.items():
        r, f = real[:, idx], fc[:, idx]
        mask = r > 0
        res[lvl] = np.mean(np.abs(f[mask] - r[mask]) / r[mask]) * 100
    return res

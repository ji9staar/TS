import numpy as np
import pandas as pd
import lsq_models as lm


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


# Показники якості на інтервалі спостереження
def fit_quality(kind, x, y):
    C = lm.fit(kind, x, y)
    e = y - lm.predict(kind, C, x)
    n, k = len(y), lm.n_params(kind)
    sse = e @ e
    r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
    dw = np.sum(np.diff(e) ** 2) / sse
    return {'параметрів': k, 'R2': r2, 'R2 скор.': 1 - (1 - r2) * (n - 1) / (n - k - 1),
            'RMSE навч.': np.sqrt(sse / n), 'AIC': n * np.log(sse / n) + 2 * k,
            'BIC': n * np.log(sse / n) + k * np.log(n), 'DW': dw}


# Перевірка екстраполяції: навчання на 80 %, прогноз на решту 20 %
def holdout(kind, x, y, share=0.8):
    m = int(len(y) * share)
    C = lm.fit(kind, x[:m], y[:m])
    p = lm.predict(kind, C, x[m:])
    return rmse(y[m:], p), np.mean(np.abs((p - y[m:]) / y[m:])) * 100


# Ковзна перевірка: кілька точок початку прогнозу, горизонт 10 % ряду
def rolling_cv(kind, x, y, starts=(0.5, 0.6, 0.7, 0.8), horizon=0.1):
    n, h = len(y), int(len(y) * horizon)
    errors = []
    for s in starts:
        m = int(n * s)
        C = lm.fit(kind, x[:m], y[:m])
        errors.append(rmse(y[m:m + h], lm.predict(kind, C, x[m:m + h])))
    return np.mean(errors)


# Порівняння всіх моделей та інтегрований вибір за сумою рангів
def compare(x, y):
    rows = {}
    for kind in lm.NAMES:
        q = fit_quality(kind, x, y)
        q['RMSE прогнозу 20 %'], q['MAPE прогнозу, %'] = holdout(kind, x, y)
        q['RMSE ковзної перев.'] = rolling_cv(kind, x, y)
        rows[lm.NAMES[kind]] = q
    t = pd.DataFrame(rows).T
    t['Сума рангів'] = t['BIC'].rank() + t['RMSE прогнозу 20 %'].rank() + t['RMSE ковзної перев.'].rank()
    return t.sort_values(['Сума рангів', 'RMSE ковзної перев.'])


# Наївний прогноз (останнє значення) як база для порівняння
def naive(y, share=0.8, starts=(0.5, 0.6, 0.7, 0.8), horizon=0.1):
    n, h, m = len(y), int(len(y) * horizon), int(len(y) * share)
    cv = np.mean([rmse(y[int(n * s):int(n * s) + h], y[int(n * s) - 1]) for s in starts])
    return rmse(y[m:], y[m - 1]), cv

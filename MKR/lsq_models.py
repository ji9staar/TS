import numpy as np


# Матриця базисних функцій для кожної моделі тренду (x - час, зведений до [0; 1])
def design(kind, x):
    if kind.startswith('poly'):
        return np.vander(x, int(kind[4:]) + 1, increasing=True)
    if kind == 'log':
        return np.column_stack([np.ones_like(x), np.log(x + 0.01)])
    if kind == 'hyper':
        return np.column_stack([np.ones_like(x), 1 / (x + 0.1)])
    if kind in ('exp', 'power'):
        return np.column_stack([np.ones_like(x), x if kind == 'exp' else np.log(x + 0.01)])
    raise ValueError(kind)


NAMES = {'poly1': 'Лінійна', 'poly2': 'Поліном 2 ст.', 'poly3': 'Поліном 3 ст.', 'poly4': 'Поліном 4 ст.',
         'poly5': 'Поліном 5 ст.', 'poly6': 'Поліном 6 ст.', 'exp': 'Експоненційна', 'log': 'Логарифмічна',
         'power': 'Степенева', 'hyper': 'Гіперболічна'}
LOG_TARGET = ('exp', 'power')


# МНК: C = (F^T F)^-1 F^T Y
def fit(kind, x, y):
    F = design(kind, x)
    target = np.log(y) if kind in LOG_TARGET else y
    C = np.linalg.solve(F.T @ F, F.T @ target)
    return C


def predict(kind, C, x):
    v = design(kind, x) @ C
    return np.exp(v) if kind in LOG_TARGET else v


def n_params(kind):
    return int(kind[4:]) + 1 if kind.startswith('poly') else 2


# Довірчий інтервал прогнозу для лінійних за параметрами моделей
def interval(kind, x_fit, y_fit, x_new, C):
    F, Fn = design(kind, x_fit), design(kind, x_new)
    e = y_fit - predict(kind, C, x_fit)
    s2 = e @ e / (len(y_fit) - F.shape[1])
    h = np.einsum('ij,jk,ik->i', Fn, np.linalg.inv(F.T @ F), Fn)
    return 1.96 * np.sqrt(s2 * (1 + h))

import numpy as np
import keras
from keras import layers
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def dow_dummies(idx):
    return np.column_stack([(idx.dayofweek == k).astype(float) for k in range(1, 7)])


# 1. Клас «статистичне навчання»: МНК-поліном за часом + ефект дня тижня
def statistical_learning(train, test_index):
    best, best_err = None, np.inf
    n_fit = int(len(train) * 0.8)
    for deg in (1, 2, 3):
        def X(idx, n0, n):
            t = (np.arange(n0, n0 + len(idx)) / n)[:, None]
            return np.hstack([t ** k for k in range(1, deg + 1)] + [dow_dummies(idx)])
        m = LinearRegression().fit(X(train.index[:n_fit], 0, n_fit), train.values[:n_fit])
        err = np.sqrt(np.mean((m.predict(X(train.index[n_fit:], n_fit, n_fit)) - train.values[n_fit:]) ** 2))
        if err < best_err:
            best, best_err = deg, err
    n = len(train)
    Xf = lambda idx, n0: np.hstack([(np.arange(n0, n0 + len(idx)) / n)[:, None] ** k for k in range(1, best + 1)]
                                   + [dow_dummies(idx)])
    m = LinearRegression().fit(Xf(train.index, 0), train.values)
    return m.predict(Xf(test_index, n)), m.predict(Xf(train.index, 0)), f'МНК: поліном {best} ст. + день тижня'


# 2. Клас «апроксимація» (ковзне вікно / експоненційне згладжування): Holt-Winters з тижневою сезонністю
def approximation(train, test_index):
    options = [(None, False), ('add', True)]
    n_fit = int(len(train) * 0.8)
    errs = []
    for trend, damped in options:
        m = ExponentialSmoothing(train.values[:n_fit], trend=trend, damped_trend=damped, seasonal='add',
                                 seasonal_periods=7, initialization_method='estimated').fit()
        errs.append(np.sqrt(np.mean((m.forecast(len(train) - n_fit) - train.values[n_fit:]) ** 2)))
    trend, damped = options[int(np.argmin(errs))]
    m = ExponentialSmoothing(train.values, trend=trend, damped_trend=damped, seasonal='add', seasonal_periods=7,
                             initialization_method='estimated').fit()
    name = 'Holt-Winters: ' + ('згасаючий тренд' if trend else 'без тренду') + ', тижнева сезонність'
    return m.forecast(len(test_index)), m.fittedvalues, name


# 3. Клас «глибинне навчання»: MLP за вікном 14 днів + календарні ознаки дня тижня
def deep_learning(train, test_index, window=14):
    mu, sd = train.mean(), train.std()
    z = (train.values - mu) / sd
    cal = lambda idx: np.column_stack([np.sin(2 * np.pi * idx.dayofweek / 7), np.cos(2 * np.pi * idx.dayofweek / 7)])
    c_tr = cal(train.index)
    X = np.array([np.concatenate([z[i - window:i], c_tr[i]]) for i in range(window, len(z))], dtype='float32')
    y = z[window:].astype('float32')
    keras.utils.set_random_seed(10)
    model = keras.Sequential([keras.Input((window + 2,)), layers.Dense(32, activation='relu'),
                              layers.Dropout(0.1), layers.Dense(16, activation='relu'), layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    model.fit(X, y, epochs=150, batch_size=16, validation_split=0.2, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
    fitted = np.concatenate([train.values[:window], model.predict(X, verbose=0)[:, 0] * sd + mu])
    buf = list(z)
    c_te = cal(test_index)
    fc = []
    for k in range(len(test_index)):
        x = np.concatenate([buf[-window:], c_te[k]])[None].astype('float32')
        p = float(model(x, training=False)[0, 0])
        fc.append(p)
        buf.append(p)
    return np.array(fc) * sd + mu, fitted, 'MLP (вікно 14 днів + день тижня)'

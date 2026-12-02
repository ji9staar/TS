import time
import numpy as np
import keras
from keras import layers


# 1. Архітектури трьох типів штучних нейронних мереж
def build(kind, window, n_features):
    inp = keras.Input(shape=(window, n_features))
    if kind == 'MLP':
        x = layers.Flatten()(inp)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dense(32, activation='relu')(x)
    elif kind == 'LSTM':
        x = layers.LSTM(32)(inp)
        x = layers.Dense(16, activation='relu')(x)
    else:
        x = layers.Conv1D(32, kernel_size=5, activation='relu', padding='causal')(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(16, kernel_size=3, activation='relu', padding='causal')(x)
        x = layers.GlobalAveragePooling1D()(x) if kind == 'CNN' else layers.Flatten()(x)
        x = layers.Dense(16, activation='relu')(x)
    out = layers.Dense(1)(x)
    model = keras.Model(inp, out, name=kind.replace('-', '_'))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=1.0), metrics=['mae'])
    return model


# 2. Навчання з ранньою зупинкою за валідаційною вибіркою (останні 20 % навчальних вікон)
def train(model, X, y, epochs=60, batch=32):
    t0 = time.perf_counter()
    hist = model.fit(X, y, validation_split=0.2, epochs=epochs, batch_size=batch, verbose=0, shuffle=True,
                     callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=8,
                                                              restore_best_weights=True)])
    return hist.history, time.perf_counter() - t0


# 3. Рекурентна екстраполяція: прогноз подається на вхід для наступного кроку
def recursive_forecast(model, z_hist, cal_future, window, use_calendar, cal_hist):
    buf = list(z_hist[-window:])
    cal_buf = list(cal_hist[-window:])
    out = []
    for c in cal_future:
        cal_buf = cal_buf[1:] + [c]
        x = np.array(buf[-window:])[:, None]
        if use_calendar:
            x = np.hstack([x, np.array(cal_buf)])
        p = float(model(x[None].astype('float32'), training=False)[0, 0])
        out.append(p)
        buf.append(p)
    return np.array(out)

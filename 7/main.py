import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
import data_prep as dp
import nn_models as nm
import evaluation as ev

warnings.filterwarnings('ignore')
keras.utils.set_random_seed(10)
os.makedirs('architecture', exist_ok=True)

WINDOW = 30
TRAIN_END = '2013-12-31'

# 1. Дані, властивості, декомпозиція
ts = dp.load('data/jena_daily.csv')
dp.explore(ts, TRAIN_END)
train, test = ts[:TRAIN_END], ts[TRAIN_END:].iloc[1:]
print(f"навчання: {len(train)} днів, екстраполяція: {len(test)} днів ({len(test) / len(train):.2f} інтервалу спостереження)")

# 2. Препроцесінг
scaler = dp.Scaler().fit(train.values)
z_train = scaler.transform(train.values)
z_all = scaler.transform(ts.values)
cal_all = dp.calendar(ts.index)
cal_train, cal_test = cal_all[:len(train)], cal_all[len(train):]

# 3. Базові (ненейромережеві) моделі для порівняння
climatology = train.groupby(train.index.dayofyear).mean()
base_clim = climatology.reindex(test.index.dayofyear).values
base_naive = np.full(len(test), train.values[-1])

# 4. Навчання та оцінювання трьох типів мереж у двох режимах входу
table, histories, forecasts = {}, {}, {}
for use_cal in (False, True):
    n_feat = 3 if use_cal else 1
    X, y = dp.make_windows(z_train, cal_train, WINDOW, use_cal)
    X_all, y_all = dp.make_windows(z_all, cal_all, WINDOW, use_cal)
    X_test, y_test = X_all[len(train) - WINDOW:], y_all[len(train) - WINDOW:]
    for kind in ('MLP', 'LSTM', 'CNN', 'CNN-Flatten'):
        name = f"{kind} ({'лаги + календар' if use_cal else 'лаги'})"
        model = nm.build(kind, WINDOW, n_feat)
        if use_cal:
            ev.draw_architecture(model, f'architecture/{kind}.png')
        hist, sec = nm.train(model, X, y)
        histories[name] = hist
        one = scaler.inverse(model.predict(X_test, verbose=0)[:, 0])
        fit = scaler.inverse(model.predict(X, verbose=0)[:, 0])
        long_fc = scaler.inverse(nm.recursive_forecast(model, z_train, cal_test, WINDOW, use_cal, cal_train))
        i_fit = ev.indicators(train.values[WINDOW:], fit)
        i_one = ev.indicators(test.values, one)
        i_long = ev.indicators(test.values, long_fc)
        table[name] = dict(params=model.count_params(), epochs=len(hist['loss']), sec=sec, fit_r2=i_fit['R2'],
                           one_rmse=i_one['RMSE'], one_mae=i_one['MAE'], long_rmse=i_long['RMSE'],
                           long_mae=i_long['MAE'], long_r2=i_long['R2'])
        forecasts[name] = (test.index, long_fc)
        print(f"{name:<31} навчено за {sec:5.1f} с, епох: {len(hist['loss'])}")

# 5. Систематизація результатів
print("\n--- Таблиця результатів (екстраполяція 2014-2016 рр.) ---")
print(f"{'модель':<31}{'парам.':>8}{'епох':>6}{'R2 навч.':>10}{'RMSE 1д':>9}{'MAE 1д':>8}"
      f"{'RMSE довг.':>12}{'MAE довг.':>11}{'R2 довг.':>10}")
for n, r in table.items():
    print(f"{n:<31}{r['params']:>8}{r['epochs']:>6}{r['fit_r2']:>10.4f}{r['one_rmse']:>9.3f}{r['one_mae']:>8.3f}"
          f"{r['long_rmse']:>12.3f}{r['long_mae']:>11.3f}{r['long_r2']:>10.4f}")
for n, fc in [('Кліматична норма (базова)', base_clim), ('Наївний прогноз (базова)', base_naive)]:
    i = ev.indicators(test.values, fc)
    print(f"{n:<31}{'':>8}{'':>6}{'':>10}{'':>9}{'':>8}{i['RMSE']:>12.3f}{i['MAE']:>11.3f}{i['R2']:>10.4f}")
best_one = min(table, key=lambda k: table[k]['one_rmse'])
best_long = min(table, key=lambda k: table[k]['long_rmse'])
print(f"\nнайкраща мережа для прогнозу на 1 добу: {best_one}")
print(f"найкраща мережа для довготривалої екстраполяції: {best_long}")

# 6. Комплексний показник ефективності структури за кількома індикаторами
m_one = min(r['one_rmse'] for r in table.values())
m_long = min(r['long_rmse'] for r in table.values())
m_par = min(r['params'] for r in table.values())
print("\n--- Комплексний показник: S = 0.4*RMSE_1д/min + 0.4*RMSE_довг/min + 0.2*параметри/min (менше - краще) ---")
for n in sorted(table, key=lambda k: 0.4 * table[k]['one_rmse'] / m_one + 0.4 * table[k]['long_rmse'] / m_long
                + 0.2 * table[k]['params'] / m_par):
    r = table[n]
    s = 0.4 * r['one_rmse'] / m_one + 0.4 * r['long_rmse'] / m_long + 0.2 * r['params'] / m_par
    print(f"{n:<31} S = {s:.3f}")
print("структури мереж збережено в папці architecture/")

ev.plot_learning(histories)
ev.plot_table(table)
ev.plot_forecasts(ts, TRAIN_END, {n: v for n, v in forecasts.items() if 'календар' not in n},
                  'Довготривала екстраполяція: мережі з входом "лише лаги"')
ev.plot_forecasts(ts, TRAIN_END, {**{n: v for n, v in forecasts.items() if 'календар' in n},
                                  'Кліматична норма': (test.index, base_clim)},
                  'Довготривала екстраполяція: мережі з входом "лаги + календар"')
plt.show()

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_loader as dl
import lsq_models as lm
import selection as sl

warnings.filterwarnings('ignore')
os.makedirs('results', exist_ok=True)
pd.set_option('display.width', 200)
KEY = {v: k for k, v in lm.NAMES.items()}

# 1. Дані та їх властивості
ts = dl.load()
y = ts.values
n = len(y)
x = np.arange(n) / (n - 1)
dl.properties(y)

# 2. Перевірка власної реалізації МНК
C = lm.fit('poly3', x, y)
print(f"\nперевірка МНК: макс. різниця коефіцієнтів з numpy.polyfit = "
      f"{np.max(np.abs(C - np.polyfit(x, y, 3)[::-1])):.2e}")

# 3. R&D: порівняння моделей тренду
table = sl.compare(x, y)
print("\n--- Порівняння моделей тренду (МНК) ---")
print(table.round(4).to_string())
best = table.index[0]
best_fit = table['R2'].idxmax()
nv_hold, nv_cv = sl.naive(y)
print(f"\nнаївний прогноз (база): RMSE прогнозу 20 % = {nv_hold:.2f}, RMSE ковзної перевірки = {nv_cv:.2f}")
print(f"найкраща модель за інтегрованим критерієм: {best}")
print(f"найбільший R2 на інтервалі спостереження: {best_fit} - але це не означає найкращий прогноз")

# 4. Прогноз за межами інтервалу спостереження (10 % довжини ряду)
h = int(n * 0.1)
x_new = np.arange(n, n + h) / (n - 1)
kind = KEY[best]
C = lm.fit(kind, x, y)
trend, fc = lm.predict(kind, C, x), lm.predict(kind, C, x_new)
ci = lm.interval(kind, x, y, x_new, C)
print(f"\n--- Прогноз моделлю '{best}' на {h} інтервалів по 30 хв (~{h // 13} торгових днів) ---")
print(f"коефіцієнти: {np.round(C, 3)}")
print(f"останнє значення = {y[-1]:.2f}, прогноз: через 1 крок = {fc[0]:.2f}, в кінці = {fc[-1]:.2f} "
      f"(95 % інтервал ±{ci[-1]:.2f})")
table.round(4).to_excel('results/trend_models.xlsx')

# 5. Візуалізація
t = np.arange(n)
fig, ax = plt.subplots(2, 1, figsize=(12, 8))
ax[0].plot(t, y, color='lightgray', label='S&P 500 (30 хв)')
for name in ['Лінійна', 'Поліном 2 ст.', 'Поліном 3 ст.', 'Поліном 6 ст.', 'Логарифмічна']:
    ax[0].plot(t, lm.predict(KEY[name], lm.fit(KEY[name], x, y), x), label=name)
ax[0].set_title('Моделі тренду на інтервалі спостереження')
ax[0].legend(fontsize=8)
ax[0].grid(True)
m = int(n * 0.8)
ax[1].plot(t, y, color='lightgray', label='S&P 500')
for name in table.index[:3].tolist() + [best_fit]:
    k = KEY[name]
    cm = lm.fit(k, x[:m], y[:m])
    ax[1].plot(t[m:], lm.predict(k, cm, x[m:]), label=f'{name} (прогноз)')
ax[1].axvline(m, color='black', linestyle='--')
ax[1].set_title('Перевірка екстраполяції: навчання 80 %, прогноз 20 %')
ax[1].legend(fontsize=8)
ax[1].grid(True)
plt.tight_layout()
plt.savefig('results/trend_models.png', dpi=120)

degrees = [f'Поліном {d} ст.' for d in range(2, 7)]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(range(1, 7), table.loc[['Лінійна'] + degrees, 'RMSE навч.'], marker='o', label='RMSE навчання')
ax[0].plot(range(1, 7), table.loc[['Лінійна'] + degrees, 'RMSE ковзної перев.'], marker='o', label='RMSE ковзної перевірки')
ax[0].plot(range(1, 7), table.loc[['Лінійна'] + degrees, 'RMSE прогнозу 20 %'], marker='o', label='RMSE прогнозу 20 %')
ax[0].set_xlabel('степінь полінома')
ax[0].set_title('Вплив складності моделі на якість')
ax[0].legend()
ax[0].grid(True)
table['Сума рангів'].plot.barh(ax=ax[1], color='steelblue')
ax[1].invert_yaxis()
ax[1].set_title('Інтегрований критерій (менше - краще)')
ax[1].grid(True, axis='x')
plt.tight_layout()
plt.savefig('results/model_selection.png', dpi=120)

fig, ax = plt.subplots(2, 1, figsize=(12, 7))
ax[0].plot(t, y, color='lightgray', label='S&P 500')
ax[0].plot(t, trend, color='tab:blue', label=f'Тренд: {best}')
ax[0].plot(np.arange(n, n + h), fc, color='tab:red', label='Прогноз')
ax[0].fill_between(np.arange(n, n + h), fc - ci, fc + ci, color='tab:red', alpha=0.15, label='95 % інтервал')
ax[0].axvline(n - 1, color='black', linestyle='--')
ax[0].set_title('Тренд та прогноз за межами інтервалу спостереження')
ax[0].legend(fontsize=8)
ax[0].grid(True)
ax[1].plot(t, y - trend, color='tab:gray')
ax[1].axhline(0, color='black')
ax[1].set_title('Залишки найкращої моделі')
ax[1].grid(True)
plt.tight_layout()
plt.savefig('results/forecast.png', dpi=120)
print("\nтаблицю та графіки збережено в папку results")
plt.show()

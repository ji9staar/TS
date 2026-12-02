import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_parser as dp
import methods as mt
import integration as ig

warnings.filterwarnings('ignore')
os.makedirs('results', exist_ok=True)
TEST_DAYS = 61
CLASSES = {'Статистичне навчання': mt.statistical_learning, 'Апроксимація': mt.approximation,
           'Глибинне навчання': mt.deep_learning}

# 1. Парсінг, попередній аналіз, показники ефективності, прогноз МНК за регіонами (І рівень, варіант 10)
d = dp.parse('data/Pr_1.xls')
dp.preliminary(d)
dp.monthly_forecast(d, 'results/sales_by_region.xlsx')

# 2. Технологія інтегрованої обробки часових рядів трьома класами методів (ІІІ рівень)
series = dp.daily_series(d)
series['Компанія (всього)'] = series.sum(axis=1)
summary, all_fc = {}, {}
for name in series.columns:
    y = series[name]
    train, test = y.iloc[:-TEST_DAYS], y.iloc[-TEST_DAYS:]
    n_fit = len(train) - TEST_DAYS
    print(f"\n==================== {name} ====================")
    print(f"середні добові продажі = {train.mean():.1f}, коеф. варіації = {train.std() / train.mean():.2f}, "
          f"вплив дня тижня (розмах середніх) = "
          f"{train.groupby(train.index.dayofweek).mean().agg(lambda s: s.max() - s.min()):.1f}")

    forecasts, val_rmse, table, labels = {}, {}, {}, {}
    for cls, fn in CLASSES.items():
        val_fc, _, _ = fn(train.iloc[:n_fit], train.index[n_fit:])
        val_rmse[cls] = np.sqrt(np.mean((val_fc - train.values[n_fit:]) ** 2))
        fc, _, label = fn(train, test.index)
        forecasts[cls], labels[cls] = fc, label
        table[cls] = ig.indicators(test.values, fc)

    w = ig.ensemble_weights(val_rmse)
    forecasts['Інтегрований прогноз'] = sum(w[c] * forecasts[c] for c in CLASSES)
    table['Інтегрований прогноз'] = ig.indicators(test.values, forecasts['Інтегрований прогноз'])
    res = ig.integrated_score(table)
    for cls in CLASSES:
        print(f"{cls:<22} модель: {labels[cls]:<46} вага в комбінації = {w[cls]:.3f}")
    print(res.round(3).to_string())
    summary[name] = res['Інтегр. оцінка']
    all_fc[name] = (test, forecasts)

# 3. Інтегрована оцінка класів методів за всіма рядами
S = pd.DataFrame(summary)
S['Середня оцінка'] = S.mean(axis=1)
S['Перемог'] = (S.drop(columns='Середня оцінка').rank(ascending=False) == 1).sum(axis=1)
print("\n==================== Інтегрована оцінка за всіма рядами ====================")
print(S.round(3).sort_values('Середня оцінка', ascending=False).to_string())

with pd.ExcelWriter('results/integrated_forecast.xlsx') as wr:
    for name, (test, fc) in all_fc.items():
        df = pd.DataFrame({'Реальні': test.values, **{k: np.round(v, 1) for k, v in fc.items()}}, index=test.index.date)
        df.to_excel(wr, sheet_name=name[:30])
    S.round(4).to_excel(wr, sheet_name='Інтегрована оцінка')
print("прогнози та оцінки збережено у файл results/integrated_forecast.xlsx")

# 4. Візуалізація
fig, axes = plt.subplots(3, 2, figsize=(14, 11))
for ax, (name, (test, fc)) in zip(axes.flat, all_fc.items()):
    hist = series[name].iloc[-TEST_DAYS - 60:-TEST_DAYS]
    ax.plot(hist.index, hist.values, color='gray', linewidth=1)
    ax.plot(test.index, test.values, color='black', linewidth=1.2, label='Реальні')
    for (k, v), c in zip(fc.items(), ['tab:blue', 'tab:green', 'tab:orange', 'tab:red']):
        ax.plot(test.index, v, color=c, linewidth=1.8 if k.startswith('Інтегр') else 1.1, label=k)
    ax.set_title(name)
    ax.tick_params(axis='x', labelsize=7)
    ax.grid(True)
axes[0, 0].legend(fontsize=7)
plt.suptitle('Прогноз добових продажів на листопад-грудень 2021 р. трьома класами методів')
plt.tight_layout()

plt.figure(figsize=(11, 4.5))
cols = [c for c in S.columns if c not in ('Середня оцінка', 'Перемог')]
x = np.arange(len(cols))
for i, (m, c) in enumerate(zip(S.index, ['tab:blue', 'tab:green', 'tab:orange', 'tab:red'])):
    plt.bar(x + i * 0.2, S.loc[m, cols], 0.2, label=m, color=c)
plt.xticks(x + 0.3, cols, rotation=15, fontsize=8)
plt.ylabel('інтегрована оцінка (0..1)')
plt.title('Інтегрована оцінка методів за рядами продажів')
plt.legend(fontsize=8)
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

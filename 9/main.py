import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_loader as dl
import hierarchy as hr

warnings.filterwarnings('ignore')
os.makedirs('results', exist_ok=True)
TEST_YEARS = 4
HORIZON = 5


def process(title, bottom, writer):
    print(f"\n==================== {title} ====================")
    H = hr.Hierarchy(bottom)
    Y = H.all_series(bottom)
    print(f"рівнів ієрархії = {len(H.levels)}, вузлів = {len(H.nodes)}, матриця S {H.S.shape}")

    # 1. Перевірка точності: навчання до 2017 р., прогноз на 2018-2021 рр.
    train, test = Y.iloc[:-TEST_YEARS], Y.iloc[-TEST_YEARS:]
    base = hr.base_all(train, TEST_YEARS)
    incoherence = np.abs(base[:, 0] - base[:, H.bottom_idx].sum(axis=1)) / test.values[:, 0] * 100
    print(f"неузгодженість базових прогнозів (Україна vs сума нижнього рівня): {incoherence.mean():.2f} %")
    results, scores = {}, {}
    base_score = hr.mape_by_level(H, test.values, base)
    scores['Базові (неузгоджені)'] = base_score
    methods = {k: v for k, v in hr.METHODS.items() if H.three_levels or k != 'Middle-out'}
    for name, fn in methods.items():
        fc = fn(H, train, base)
        results[name] = fc
        scores[name] = hr.mape_by_level(H, test.values, fc)
    table = pd.DataFrame(scores).T
    table['Середня MAPE'] = table.mean(axis=1)
    print(f"\n--- MAPE (%) прогнозу на {test.index[0]}-{test.index[-1]} рр. за рівнями ієрархії ---")
    print(table.round(2).to_string())
    best = table.drop('Базові (неузгоджені)')['Середня MAPE'].idxmin()
    print(f"оптимальний метод для датасету: {best}")

    # 2. Прогноз на 2022-2026 рр. усіма методами за повними даними
    base_f = hr.base_all(Y, HORIZON)
    future_idx = range(Y.index[-1] + 1, Y.index[-1] + 1 + HORIZON)
    future = {name: fn(H, Y, base_f) for name, fn in methods.items()}
    country = pd.DataFrame({n: f[:, 0] for n, f in future.items()}, index=future_idx).round(0)
    print(f"\n--- Прогноз для України на {future_idx[0]}-{future_idx[-1]} рр. ---")
    print(country.to_string())
    reg = pd.DataFrame(future[best][:, H.levels['Регіони']], index=future_idx, columns=H.regions).T.round(0)
    reg.insert(0, str(Y.index[-1]), Y.iloc[-1, H.levels['Регіони']].values)
    print(f"\n--- Прогноз за регіонами ({best}), топ-8 за {Y.index[-1]} р. ---")
    print(reg.sort_values(str(Y.index[-1]), ascending=False).head(8).to_string())
    table.round(3).to_excel(writer, sheet_name=f'{title[:12]} точність')
    country.to_excel(writer, sheet_name=f'{title[:12]} Україна')
    reg.to_excel(writer, sheet_name=f'{title[:12]} регіони')

    # 3. Візуалізація
    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    a = ax[0, 0]
    a.plot(Y.index, Y['Україна'], color='black', linewidth=2, label='Україна (факт)')
    for (n, f), c in zip(results.items(), plt.cm.tab10.colors):
        a.plot(test.index, f[:, 0], '--', color=c, label=n)
    a.axvline(Y.index[-TEST_YEARS] - 0.5, color='gray', linestyle=':')
    a.set_title(f'{title}: перевірка методів на {test.index[0]}-{test.index[-1]} рр. (Україна)')
    a.legend(fontsize=8)
    a.grid(True)
    a = ax[0, 1]
    table.drop(columns='Середня MAPE').plot.bar(ax=a, rot=20)
    a.set_title('MAPE за рівнями ієрархії, %')
    a.tick_params(axis='x', labelsize=8)
    a.grid(True, axis='y')
    a = ax[1, 0]
    a.plot(Y.index, Y['Україна'], color='black', linewidth=2, label='Україна (факт)')
    for (n, f), c in zip(future.items(), plt.cm.tab10.colors):
        a.plot(list(future_idx), f[:, 0], marker='o', markersize=3, color=c, label=n)
    a.set_title(f'Прогноз для України на {future_idx[0]}-{future_idx[-1]} рр.')
    a.legend(fontsize=8)
    a.grid(True)
    a = ax[1, 1]
    top = Y.iloc[-1, H.levels['Регіони']].sort_values(ascending=False).index[:6]
    for r, c in zip(top, plt.cm.tab10.colors):
        j = H.regions.index(r)
        a.plot(Y.index[-15:], Y[r].iloc[-15:], color=c, label=r)
        a.plot([Y.index[-1]] + list(future_idx), [Y[r].iloc[-1]] + list(future[best][:, 1 + j]), '--', color=c)
    a.set_title(f'Найбільші регіони: факт та прогноз ({best})')
    a.legend(fontsize=8)
    a.grid(True)
    plt.tight_layout()
    return table


d, years = dl.parse('data/4_dataset_POPULATION_MARRIAGE_DIVORCE.xlsx')
mar = dl.marriages(d, years)
div = dl.divorces(d, years)
with pd.ExcelWriter('results/hierarchical_forecast.xlsx') as w:
    t1 = process('Шлюби', mar, w)
    t2 = process('Розлучення', div, w)
print("\nрезультати збережено у файл results/hierarchical_forecast.xlsx")
plt.show()

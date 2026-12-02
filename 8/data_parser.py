import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MONTHS = ['Січ', 'Лют', 'Бер', 'Кві', 'Тра', 'Чер', 'Лип', 'Сер', 'Вер', 'Жов', 'Лис', 'Гру']


# 1. Парсінг файлу параметрів Pr_1.xls та прив'язка магазинів до регіонів
def parse(filename):
    d = pd.read_excel(filename)
    shops = d[['Код магазину.1', 'Регіон']].dropna().rename(columns={'Код магазину.1': 'Код магазину'})
    d = d.drop(columns=[c for c in d.columns if c.startswith('Unnamed') or c in ('Код магазину.1', 'Регіон')])
    d = d.merge(shops, on='Код магазину', how='left')
    d['Продаж'] = d['КільКість реалізацій'] * d['Ціна реализації']
    d['Прибуток'] = d['КільКість реалізацій'] * (d['Ціна реализації'] - d['Собівартість одиниці'])
    print(f"Pr_1.xls: записів = {len(d)}, магазинів = {d['Код магазину'].nunique()}, регіонів = {d['Регіон'].nunique()}, "
          f"період {d['Дата'].min().date()} - {d['Дата'].max().date()}")
    return d


# 2. Попередній аналіз та показники ефективності
def preliminary(d):
    print("\n--- Попередній аналіз ---")
    print(f"пропуски регіону: {d['Регіон'].isna().sum()}, від'ємні ціни: {(d['Ціна реализації'] < 0).sum()}, "
          f"продаж нижче собівартості: {(d['Ціна реализації'] < d['Собівартість одиниці']).mean() * 100:.1f} % записів")
    print(f"обсяг продажу за рік = {d['Продаж'].sum():.0f}, прибуток = {d['Прибуток'].sum():.0f}, "
          f"рентабельність = {d['Прибуток'].sum() / d['Продаж'].sum() * 100:.1f} %")
    reg = d.groupby('Регіон').agg(Продаж=('Продаж', 'sum'), Прибуток=('Прибуток', 'sum'),
                                  Магазинів=('Код магазину', 'nunique'), Реалізацій=('КільКість реалізацій', 'sum'))
    reg['Рентабельність, %'] = reg['Прибуток'] / reg['Продаж'] * 100
    reg['Продаж на магазин'] = reg['Продаж'] / reg['Магазинів']
    print("\nПоказники ефективності за регіонами:")
    print(reg.sort_values('Продаж', ascending=False).round(1).to_string())
    return reg


# 3. Місячна динаміка продажів за регіонами та прогноз МНК на 6 місяців (варіант 10, І рівень)
def monthly_forecast(d, out_file, horizon=6):
    m = d.pivot_table(index=d['Дата'].dt.month, columns='Регіон', values='Продаж', aggfunc='sum')
    t = np.arange(1, 13)
    tf = np.arange(13, 13 + horizon)
    rows = {}
    plt.figure(figsize=(12, 5))
    print("\n--- МНК-модель місячних продажів: лінійний тренд y = b0 + b1*t, сезонні індекси місяців ---")
    for reg in m.columns:
        c = np.polyfit(t, m[reg].values, 1)
        trend = np.polyval(c, t)
        index = m[reg].values / trend
        fc = np.polyval(c, tf) * index[:horizon]
        r2 = 1 - np.sum((m[reg].values - trend) ** 2) / np.sum((m[reg].values - m[reg].mean()) ** 2)
        print(f"{reg:<20} b0 = {c[1]:9.0f}, b1 = {c[0]:+8.0f} за місяць, R2 тренду = {r2:.3f}, "
              f"сезонні індекси Січ-Чер: {', '.join(f'{v:.2f}' for v in index[:horizon])}")
        rows[reg] = list(fc)
        p = plt.plot(t, m[reg].values, marker='o', label=reg)
        plt.plot(t, trend, ':', color=p[0].get_color())
        plt.plot(np.concatenate([[12], tf]), np.concatenate([[m[reg].values[-1]], fc]), '--', marker='s',
                 color=p[0].get_color())
    plt.axvline(12.5, color='black', linestyle=':')
    plt.xticks(np.arange(1, 13 + horizon), MONTHS + [f'{x} 2022' for x in MONTHS[:horizon]], rotation=45)
    plt.title('Місячні продажі за регіонами: МНК-тренд (пунктир) та прогноз «тренд × сезонний індекс» на 6 місяців')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    table = pd.DataFrame(rows, index=[f'{x} 2022' for x in MONTHS[:horizon]]).round(0)
    print("\n--- Прогноз місячних продажів за регіонами на 6 місяців 2022 р. (МНК) ---")
    print(table.to_string())
    with pd.ExcelWriter(out_file) as w:
        m.round(0).rename(index=lambda i: MONTHS[i - 1]).to_excel(w, sheet_name='Продажі 2021')
        table.to_excel(w, sheet_name='Прогноз МНК 2022')
    print(f"таблиці збережено у файл {out_file}")
    return m


# 4. Добові ряди продажів за регіонами для технології прогнозування
def daily_series(d):
    s = d.pivot_table(index='Дата', columns='Регіон', values='Продаж', aggfunc='sum')
    s = s.reindex(pd.date_range('2021-01-01', '2021-12-31')).fillna(0)
    return s

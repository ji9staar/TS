import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
FILTERS = {'Вік': 'Не застосовується', 'Стать': 'Не застосовується', 'Місяць реєстрації події': 'Не застосовується',
           'Громадянство жінки': 'Усього', 'Громадянство чоловіка': 'Усього'}


# 1. Парсинг датасету та вибір агрегованих рядків
def parse(filename):
    d = pd.read_excel(filename)
    years = list(d.columns[17:])
    for col, val in FILTERS.items():
        d = d[d[col] == val]
    print(f"Датасет: {filename}, показників: {d['Показник'].nunique()}, років: {years[0]}-{years[-1]}")
    return d, years


# 2. Ієрархія шлюбів: Україна -> регіон -> тип місцевості (3 рівні)
def marriages(d, years):
    m = d[(d['Показник'] == 'Кількість зареєстрованих шлюбів') & (d['Територіальний розріз'] != 'Україна')]
    bottom = m[m['Тип місцевості'] != 'Загалом'].set_index(['Територіальний розріз', 'Тип місцевості'])[years].T
    ukraine = d[(d['Показник'] == 'Кількість зареєстрованих шлюбів') & (d['Територіальний розріз'] == 'Україна') &
                (d['Тип місцевості'] == 'Загалом')][years].values[0]
    return prepare(bottom, ukraine, 'шлюби')


# 3. Ієрархія розлучень: Україна -> регіон (2 рівні; розподіл за органом, що розірвав шлюб, є лише з 2019 р.)
def divorces(d, years):
    m = d[(d['Показник'] == 'Кількість розірвань шлюбів') & (d['Порядок розірвання шлюбу'] == 'Загалом')]
    bottom = m[m['Територіальний розріз'] != 'Україна'].set_index('Територіальний розріз')[years].T
    ukraine = m[m['Територіальний розріз'] == 'Україна'][years].values[0]
    return prepare(bottom, ukraine, 'розлучення')


# 4. Попередня обробка: роки з 1990 р.; АРК та м. Севастополь вилучено (з 2014 р. дані відсутні),
#    тому верхній рівень - Україна без АРК і Севастополя; поодинокі пропуски замінено нулями
EXCLUDE = ['Автономна Республіка Крим', 'Севастополь']


def prepare(bottom, ukraine, name):
    bottom.index = bottom.index.astype(int)
    official = pd.Series(ukraine, index=bottom.index)
    bottom = bottom.loc[1990:].fillna(0)
    level0 = bottom.columns.get_level_values(0) if isinstance(bottom.columns, pd.MultiIndex) else bottom.columns
    excluded = bottom.loc[:, level0.isin(EXCLUDE)].sum(axis=1)
    bottom = bottom.loc[:, ~level0.isin(EXCLUDE)]
    ukraine = official.loc[1990:] - excluded
    regions = bottom.T.groupby(level=0).sum().T
    gap = np.abs(regions.sum(axis=1) - ukraine).max() / ukraine.mean() * 100
    print(f"\n--- {name}: регіонів = {regions.shape[1]}, нижніх рядів = {bottom.shape[1]}, років = {len(bottom)} ---")
    print(f"макс. розбіжність суми нижнього рівня з показником України = {gap:.3f} %")
    print(f"Україна: {ukraine.loc[1990]:.0f} (1990) -> {ukraine.loc[2013]:.0f} (2013) -> {ukraine.loc[2021]:.0f} (2021), "
          f"мін. {ukraine.min():.0f} у {ukraine.idxmin()} р.")
    share = regions.loc[2021].sort_values(ascending=False) / regions.loc[2021].sum() * 100
    print("найбільші регіони у 2021 р.: " + ', '.join(f'{k} {v:.1f} %' for k, v in share.head(5).items()))
    print(f"частка АРК та Севастополя у 2013 р. (вилучено) = {excluded.loc[2013] / official.loc[2013] * 100:.1f} %")
    if isinstance(bottom.columns, pd.MultiIndex):
        sub = bottom.T.groupby(level=1).sum().T
        print("структура нижнього рівня у 2021 р.: " +
              ', '.join(f'{k} {v / sub.loc[2021].sum() * 100:.1f} %' for k, v in sub.loc[2021].items()))
    return bottom

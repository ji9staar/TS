import numpy as np
import pandas as pd

# ваги індикаторів у інтегрованій оцінці та напрям оптимізації
WEIGHTS = {'RMSE': 0.3, 'MAE': 0.2, 'sMAPE': 0.2, 'R2': 0.2, '|Bias|': 0.1}
MAXIMIZE = {'R2'}


# 1. Індикатори якості прогнозу
def indicators(real, pred):
    e = pred - real
    return {'RMSE': np.sqrt(np.mean(e ** 2)), 'MAE': np.mean(np.abs(e)),
            'sMAPE': np.mean(2 * np.abs(e) / (np.abs(real) + np.abs(pred) + 1e-9)) * 100,
            'R2': 1 - np.sum(e ** 2) / np.sum((real - real.mean()) ** 2), '|Bias|': abs(np.mean(e))}


# 2. Інтегрована оцінка: нормування індикаторів min-max та зважена адитивна згортка
def integrated_score(table):
    df = pd.DataFrame(table).T
    score = pd.Series(0.0, index=df.index)
    for k, w in WEIGHTS.items():
        lo, hi = df[k].min(), df[k].max()
        norm = (df[k] - lo) / (hi - lo) if hi > lo else pd.Series(1.0, index=df.index)
        score += w * (norm if k in MAXIMIZE else 1 - norm)
    df['Інтегр. оцінка'] = score
    return df.sort_values('Інтегр. оцінка', ascending=False)


# 3. Інтегрований прогноз: комбінація методів з вагами, оберненими до квадрату похибки на валідації
def ensemble_weights(val_rmse):
    inv = {k: 1 / v ** 2 for k, v in val_rmse.items()}
    s = sum(inv.values())
    return {k: v / s for k, v in inv.items()}

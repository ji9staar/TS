import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# 1. Індикатори якості
def indicators(real, pred):
    e = pred - real
    rmse = np.sqrt(np.mean(e ** 2))
    return {'RMSE': rmse, 'MAE': np.mean(np.abs(e)), 'R2': 1 - np.sum(e ** 2) / np.sum((real - real.mean()) ** 2)}


# 2. Графічне представлення структури нейромережі (зберігається у файл проекту)
def draw_architecture(model, filename):
    rows = [('Input', str(tuple(model.input_shape[1:])), 0)]
    for layer in model.layers[1:]:
        cfg = layer.get_config()
        desc = layer.__class__.__name__
        if 'units' in cfg:
            desc += f" ({cfg['units']}" + (f", {cfg['activation']})" if cfg.get('activation') not in (None, 'linear', 'tanh') else ')')
        if 'filters' in cfg:
            desc += f" ({cfg['filters']} фільтрів, ядро {cfg['kernel_size'][0]}, {cfg['activation']})"
        rows.append((desc, str(tuple(layer.output.shape[1:])), layer.count_params()))
    fig, ax = plt.subplots(figsize=(6, 1.0 * len(rows) + 0.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-len(rows), 1)
    ax.axis('off')
    for i, (name, shape, params) in enumerate(rows):
        y = -i
        ax.add_patch(FancyBboxPatch((1.5, y - 0.3), 7, 0.6, boxstyle='round,pad=0.02', fc='white', ec='black'))
        ax.text(5, y + 0.07, name, ha='center', va='center', fontsize=10)
        ax.text(5, y - 0.17, f'вихід {shape}, параметрів: {params}', ha='center', va='center', fontsize=8)
        if i:
            ax.annotate('', xy=(5, y + 0.3), xytext=(5, y + 0.7), arrowprops=dict(arrowstyle='-|>', color='black'))
    ax.set_title(f'Архітектура мережі {model.name} (усього параметрів: {model.count_params()})', fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)


# 3. Візуалізація
def plot_learning(histories):
    plt.figure(figsize=(12, 4))
    for name, h in histories.items():
        plt.plot(h['val_loss'], label=name)
    plt.yscale('log')
    plt.xlabel('епоха')
    plt.ylabel('val loss (Huber)')
    plt.title('Криві навчання: функція втрат на валідаційній вибірці')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()


def plot_forecasts(ts, train_end, forecasts, title):
    plt.figure(figsize=(13, 5))
    plt.plot(ts.index, ts.values, color='lightgray', label='Реальні дані')
    for name, (idx, fc) in forecasts.items():
        plt.plot(idx, fc, linewidth=1.3, label=name)
    plt.axvline(ts[:train_end].index[-1], color='black', linestyle='--')
    plt.title(title)
    plt.ylabel('°C')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()


def plot_table(table):
    names = list(table)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
    for a, key, title in zip(ax, ['one_rmse', 'long_rmse', 'long_r2'],
                             ['RMSE прогнозу на 1 добу', 'RMSE довготривалої екстраполяції', 'R² довготривалої екстраполяції']):
        a.barh(names, [table[n][key] for n in names], color='steelblue')
        a.set_title(title)
        a.grid(True, axis='x')
        a.tick_params(axis='y', labelsize=8)
    plt.tight_layout()

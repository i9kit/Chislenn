"""Лабораторная работа 3: основы статистики и визуализации данных.

Запуск: python lab3.py
Результаты сохраняются в папку results рядом со скриптом.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Сохранение графиков, в том числе без графического интерфейса
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SEED = 67
rng = np.random.default_rng(SEED)
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES = ["setosa", "versicolor", "virginica"]
COLORS = dict(zip(SPECIES, ["#0072B2", "#E69F00", "#009E73"]))
SAMPLE_COLORS = dict(zip(["A", "B", "C"], ["#0072B2", "#D55E00", "#009E73"]))
NAMES = dict(zip(FEATURES, ["Длина чашелистика", "Ширина чашелистика",
                            "Длина лепестка", "Ширина лепестка"]))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.grid": True,
                     "grid.alpha": 0.18})


def save_png(fig, filename):
    fig.savefig(OUT / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_html(fig, filename):
    # Встроенный JavaScript: интернет при открытии не нужен.
    fig.write_html(OUT / filename, include_plotlyjs=True, full_html=True)


def save_table(df, filename, index=True):
    df.to_csv(OUT / filename, index=index, encoding="utf-8-sig")


def show(title, obj):
    print(f"\n{title}\n{obj.to_string() if hasattr(obj, 'to_string') else obj}")


# 1. Подготовка данных
A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)
C = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
rng.shuffle(C)
synthetic = pd.DataFrame({"A": A, "B": B, "C": C})
save_table(synthetic, "synthetic.csv", index=False)

iris_data = load_iris(as_frame=True)
iris = iris_data.data.copy()
iris.columns = FEATURES
iris["species"] = iris_data.target.map(dict(enumerate(iris_data.target_names)))
save_table(iris, "iris.csv", index=False)
counts = iris["species"].value_counts().reindex(SPECIES)
species_counts = pd.DataFrame({"count": counts, "share": counts / len(iris)})
save_table(species_counts, "species_counts.csv")
show("Первые пять строк Iris", iris.head())
show("Размер таблицы", iris.shape)
show("Типы столбцов", iris.dtypes)
show("Пропуски", iris.isna().sum())
show("Количество растений и доля", species_counts)

# 2. Сводные характеристики
def describe(frame):
    result = pd.DataFrame({
        "n": frame.count(),
        "min": frame.min(),
        "max": frame.max(),
        "mean": frame.mean(),
        "median": frame.median(),
        "std": frame.std(ddof=1),
        "Q1": frame.quantile(0.25),
        "Q3": frame.quantile(0.75),
    })
    result["range"] = result["max"] - result["min"]
    result["IQR"] = result["Q3"] - result["Q1"]
    return result


stats_synthetic = describe(synthetic)
stats_iris = describe(iris[FEATURES])
petal_groups = iris.groupby("species")["petal_length"].agg(
    n="count", mean="mean", median="median", std="std").reindex(SPECIES)
# Дополнительно: квартили для сопоставления с boxplot.
petal_groups["Q1"] = iris.groupby("species")["petal_length"].quantile(0.25)
petal_groups["Q3"] = iris.groupby("species")["petal_length"].quantile(0.75)
petal_groups["IQR"] = petal_groups["Q3"] - petal_groups["Q1"]
save_table(stats_synthetic, "stats_synthetic.csv")
save_table(stats_iris, "stats_iris.csv")
save_table(petal_groups, "petal_length_by_species.csv")
show("Статистика синтетических выборок", stats_synthetic.round(4))
show("Статистика Iris", stats_iris.round(4))
show("Длина лепестка по видам", petal_groups.round(4))

A_sorted = np.sort(A)
save_table(pd.DataFrame({"A_sorted": A_sorted}), "A_sorted.csv", index=False)
show("Первые 5 значений вариационного ряда A", A_sorted[:5].round(5))
show("Последние 5 значений вариационного ряда A", A_sorted[-5:].round(5))
show("Наибольшее стандартное отклонение", stats_synthetic["std"].idxmax())
show("Наибольший IQR в Iris", stats_iris["IQR"].idxmax())

# 3.1. Гистограммы A, B и C: Matplotlib + Plotly.
# Общий диапазон с целочисленными внешними границами, 20 равных интервалов.
lo = np.floor(synthetic.min().min())
hi = np.ceil(synthetic.max().max())
edges = np.linspace(lo, hi, 21)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True,
                         constrained_layout=True)
interactive = make_subplots(rows=1, cols=3, subplot_titles=["A", "B", "C"],
                            shared_yaxes=True)
for i, (name, ax) in enumerate(zip(synthetic.columns, axes), 1):
    values = synthetic[name]
    ax.hist(values, bins=edges, color=SAMPLE_COLORS[name], alpha=0.78,
            edgecolor="white", linewidth=0.7)
    ax.axvline(values.mean(), color="#B22222", linewidth=2, label="Среднее")
    ax.axvline(values.median(), color="#202020", linestyle="--", linewidth=2,
               label="Медиана")
    ax.set(title=f"Выборка {name}", xlabel="Значение (безразм.)", xlim=(lo, hi))
    ax.legend(fontsize=8, loc="upper right")
    # Общие границы и одинаковые фактические частоты для обеих библиотек.
    frequencies, _ = np.histogram(values, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    intervals = [f"[{l:.2f}; {r:.2f}{']' if j == 19 else ')'}"
                 for j, (l, r) in enumerate(zip(edges[:-1], edges[1:]))]
    interactive.add_trace(go.Bar(x=centers, y=frequencies, width=np.diff(edges),
        marker_color=SAMPLE_COLORS[name], marker_line_width=0.5,
        marker_line_color="white", customdata=intervals, name=name,
        showlegend=False, hovertemplate="Интервал %{customdata}<br>Число: %{y}<extra></extra>"),
        row=1, col=i)
    # Отдельные линии с подписями в легенде.
    ymax = int(frequencies.max())
    for yvalue, color, dash, label in [
        (values.mean(), "#B22222", "solid", "Среднее"),
        (values.median(), "#202020", "dash", "Медиана")
    ]:
        interactive.add_trace(go.Scatter(x=[yvalue, yvalue], y=[0, ymax],
            mode="lines", name=label, legendgroup=label, showlegend=(i == 1),
            line=dict(color=color, dash=dash, width=2),
            hovertemplate=f"{label}: %{{x:.4f}}<extra></extra>"), row=1, col=i)
    interactive.update_xaxes(title_text="Значение (безразм.)",
                             range=[lo, hi], row=1, col=i)
axes[0].set_ylabel("Число наблюдений")
fig.suptitle("Распределения синтетических выборок: 20 общих интервалов",
             fontsize=15, fontweight="bold")
save_png(fig, "01_histograms.png")
interactive.update_yaxes(title_text="Число наблюдений", row=1, col=1)
interactive.update_yaxes(rangemode="tozero")
interactive.update_layout(title="Распределения A, B, C: общие 20 интервалов",
                          template="plotly_white", height=470, bargap=0)
save_html(interactive, "01_histograms.html")

# 3.2. Сравнение количества интервалов для C.
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, constrained_layout=True)
for ax, bins in zip(axes, [5, 15, 40]):
    ax.hist(C, bins=np.linspace(lo, hi, bins + 1), color=SAMPLE_COLORS["C"],
            edgecolor="white")
    ax.set(title=f"{bins} интервалов", xlabel="Значение (безразм.)",
           ylabel="Число наблюдений", xlim=(lo, hi))
fig.suptitle("Выборка C при разной детализации гистограммы", fontsize=15,
             fontweight="bold")
save_png(fig, "02_histogram_bins.png")

# 3.3. Частоты категорий Iris.
fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
bars = ax.bar(SPECIES, counts, color=[COLORS[s] for s in SPECIES], width=0.55)
ax.bar_label(bars, labels=[f"{n} ({n / len(iris):.1%})" for n in counts], padding=5)
ax.set(title="Количество растений по видам Iris", xlabel="Вид",
       ylabel="Число растений", ylim=(0, 65))
save_png(fig, "03_species_counts.png")

# 3.4. Ящик с усами: усы до крайних наблюдений в пределах 1.5 IQR.
fig, ax = plt.subplots(figsize=(7.5, 4.7), constrained_layout=True)
group_values = [iris.loc[iris["species"] == s, "petal_length"].to_numpy()
                for s in SPECIES]
box = ax.boxplot(group_values, whis=1.5, patch_artist=True, showfliers=True,
                 medianprops={"color": "#111111", "linewidth": 2})
for patch, s in zip(box["boxes"], SPECIES):
    patch.set_facecolor(COLORS[s])
    patch.set_alpha(0.55)
ax.set_xticks(range(1, 4), SPECIES)
ax.set(title="Длина лепестка по видам Iris", xlabel="Вид",
       ylabel="Длина лепестка (см)")
save_png(fig, "04_boxplot.png")

# 3.5. Диаграмма рассеяния: Matplotlib + Plotly.
def scatter_pair(x, y, filename):
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    interactive = go.Figure()
    for s in SPECIES:
        data = iris[iris["species"] == s]
        ax.scatter(data[x], data[y], label=s, c=COLORS[s], s=40,
                   alpha=0.78, edgecolors="white", linewidths=0.4)
        interactive.add_trace(go.Scatter(x=data[x], y=data[y], mode="markers",
            name=s, marker=dict(color=COLORS[s], size=9, opacity=0.78)))
    title = f"{NAMES[y]} и {NAMES[x].lower()} по видам Iris"
    ax.set(title=title, xlabel=f"{NAMES[x]} (см)", ylabel=f"{NAMES[y]} (см)")
    ax.legend(title="Вид")
    save_png(fig, f"{filename}.png")
    interactive.update_layout(title=title, xaxis_title=f"{NAMES[x]} (см)",
        yaxis_title=f"{NAMES[y]} (см)", template="plotly_white", legend_title="Вид")
    save_html(interactive, f"{filename}.html")


scatter_pair("petal_length", "petal_width", "05_scatter")

# 3.6. Корреляции Пирсона только для четырёх измерений.
corr = iris[FEATURES].corr(method="pearson")
save_table(corr, "correlation.csv")
show("Матрица корреляций Пирсона", corr.round(4))
fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.grid(False)
ax.set_xticks(range(4), FEATURES, rotation=25, ha="right")
ax.set_yticks(range(4), FEATURES)
for row in range(4):
    for col in range(4):
        r = corr.iloc[row, col]
        ax.text(col, row, f"{r:.2f}", ha="center", va="center",
                color="white" if abs(r) > 0.65 else "#111111")
ax.set(title="Корреляции Пирсона между измерениями Iris",
       xlabel="Признак", ylabel="Признак")
fig.colorbar(im, ax=ax, label="Коэффициент r")
save_png(fig, "06_correlation.png")
heatmap = go.Figure(go.Heatmap(z=corr.to_numpy(), x=FEATURES, y=FEATURES,
    zmin=-1, zmax=1, zmid=0, colorscale="RdBu_r",
    text=np.round(corr.to_numpy(), 2), texttemplate="%{z:.2f}",
    colorbar=dict(title="r"), hovertemplate="%{y} / %{x}<br>r=%{z:.4f}<extra></extra>"))
heatmap.update_layout(title="Корреляции Пирсона между четырьмя измерениями Iris",
    xaxis_title="Признак", yaxis_title="Признак", template="plotly_white",
    yaxis_autorange="reversed", height=570)
save_html(heatmap, "06_correlation.html")

# 3.7. Максимум модуля корреляции среди разных признаков.
rows, cols = np.triu_indices(len(FEATURES), k=1)
idx = np.argmax(np.abs(corr.to_numpy()[rows, cols]))
x_best, y_best = FEATURES[rows[idx]], FEATURES[cols[idx]]
r_best = corr.loc[x_best, y_best]
show("Наибольшая по модулю корреляция", f"{x_best}, {y_best}: r={r_best:.6f}")
if (x_best, y_best) != ("petal_length", "petal_width"):
    scatter_pair(x_best, y_best, "07_max_correlation")
# Для Iris это та же пара, поэтому используется рисунок 05.

# 3.8. Эмпирические функции распределения.
def ecdf(values, left_edge, right_edge):
    # Группируем одинаковые значения: скачок равен их относительной частоте.
    unique, frequency = np.unique(values, return_counts=True)
    cumulative = np.cumsum(frequency) / len(values)
    return np.r_[left_edge, unique, right_edge], np.r_[0, cumulative, 1]


def draw_ecdf(groups, colors, xlabel, title, filename, threshold=None):
    left_edge = min(np.min(v) for v in groups.values())
    right_edge = max(np.max(v) for v in groups.values())
    pad = (right_edge - left_edge) * 0.04
    fig, ax = plt.subplots(figsize=(9, 6.1), constrained_layout=True)
    for name, values in groups.items():
        x, y = ecdf(values, left_edge - pad, right_edge + pad)
        med = np.median(values)
        ax.step(x, y, where="post", linewidth=2, color=colors[name], label=name)
        ax.axvline(med, color=colors[name], linestyle="--", alpha=0.8,
                   label=f"Медиана {name}: {med:.3g}")
        # При дискретных данных F(med) не обязана равняться 0.5.
        ax.scatter([med], [np.mean(values <= med)], color=colors[name],
                   s=36, zorder=5)
    ax.axhline(0.5, color="#666666", linestyle=":", label="Уровень 0,5")
    if threshold is not None:
        ax.axvline(threshold, color="#8C3C99", linestyle=":", label="Порог 4 см")
        for name, values in groups.items():
            ax.scatter(threshold, np.mean(values <= threshold),
                       color=colors[name], edgecolors="white", s=65, zorder=6)
    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля наблюдений",
           ylim=(-0.035, 1.035), xlim=(left_edge - pad, right_edge + pad))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9, ncol=3, frameon=False)
    save_png(fig, filename)


draw_ecdf({name: synthetic[name].to_numpy() for name in synthetic},
          SAMPLE_COLORS, "Значение (безразм.)", "Эмпирические функции A, B, C",
          "08a_ecdf_synthetic.png")
draw_ecdf(dict(zip(SPECIES, group_values)), COLORS, "Длина лепестка (см)",
          "Эмпирические функции длины лепестка по видам Iris",
          "08b_ecdf_iris.png", threshold=4)
threshold_results = pd.DataFrame({
    "n": [len(v) for v in group_values],
    "count_le_4": [int(np.sum(v <= 4)) for v in group_values],
    "share_le_4": [np.mean(v <= 4) for v in group_values],
    "median": [np.median(v) for v in group_values],
    "F_at_median": [np.mean(v <= np.median(v)) for v in group_values],
}, index=pd.Index(SPECIES, name="species"))
save_table(threshold_results, "ecdf_iris.csv")
show("Доля растений с длиной лепестка ≤ 4 см", threshold_results)

# 4. Наблюдения и гипотезы приведены в отдельном отчёте lab3.md.

# 5. Бутстреп: вид versicolor, 1000 выборок размера n с возвращением.
original = iris.loc[iris["species"] == "versicolor", "petal_length"].to_numpy()
n = len(original)
original_mean = original.mean()
original_median = np.median(original)
# Продолжаем состояние того же генератора, инициализированного в разделе 1.
resamples = rng.choice(original, size=(1000, n), replace=True)
bootstrap = pd.DataFrame({"iteration": np.arange(1, 1001),
                          "mean": resamples.mean(axis=1),
                          "median": np.median(resamples, axis=1)})
save_table(bootstrap, "bootstrap.csv", index=False)
bootstrap_stats = describe(bootstrap[["mean", "median"]])
bootstrap_stats.insert(0, "original", [original_mean, original_median])
save_table(bootstrap_stats, "bootstrap_stats.csv")
show("Бутстреп: сводные показатели среднего и медианы", bootstrap_stats.round(5))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True,
                         constrained_layout=True)
b_lo = min(bootstrap["mean"].min(), bootstrap["median"].min())
b_hi = max(bootstrap["mean"].max(), bootstrap["median"].max())
b_edges = np.linspace(b_lo, b_hi, 21)
for ax, column, label, orig, color in zip(axes, ["mean", "median"],
    ["Среднее", "Медиана"], [original_mean, original_median],
    ["#0072B2", "#009E73"]):
    ax.hist(bootstrap[column], bins=b_edges, color=color, alpha=0.8,
            edgecolor="white")
    ax.axvline(orig, color="#B22222", linewidth=2, label=f"Исходное: {orig:.3f} см")
    ax.set(title=label, xlabel=f"{label} (см)", ylabel="Число бутстреп-выборок")
    ax.legend(fontsize=9)
fig.suptitle("Бутстреп длины лепестка Iris versicolor (1000 повторов)",
             fontsize=15, fontweight="bold")
save_png(fig, "09_bootstrap.png")

# Проверки на корректность подсчётов.
assert synthetic.shape == (1000, 3) and iris.shape == (150, 5)
assert not synthetic.isna().any().any() and not iris.isna().any().any()
assert (counts == 50).all() and len(bootstrap) == 1000
assert np.allclose(stats_synthetic["IQR"], stats_synthetic["Q3"] - stats_synthetic["Q1"])
assert np.allclose(corr, corr.T)
assert np.allclose(np.diag(corr), 1)
assert np.allclose(threshold_results["share_le_4"], threshold_results["count_le_4"] / 50)
assert np.all(np.diff(A_sorted) >= 0)
for name in synthetic:
    assert np.histogram(synthetic[name], bins=edges)[0].sum() == 1000
print(f"\nГотово: результаты сохранены в {OUT}")

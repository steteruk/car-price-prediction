"""Streamlit-сервис: предсказание стоимости подержанных автомобилей.

Запуск: streamlit run app.py
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "car_price_model.pickle"
DATA_PATH = BASE_DIR / "train.csv"

# ── Палитра (валидированная категориальная: синий, оранжевый, аква, жёлтый) ──
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, INK_2, GRID, SURFACE, MID = "#191919", "#666666", "#e6e8eb", "#ffffff", "#efefef"
# дивергентная пара синий ↔ красный с нейтрально-серой серединой
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
CMAP_DIV = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#338ced", "#0e3d7e"])

RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]  # max_torque_rpm — опционально (вытаскивается из torque, если тот строкой)
NUM_PARSE = ["mileage", "engine", "max_power"]

st.set_page_config(page_title="Оценка стоимости авто", page_icon="🚗", layout="wide")

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "600", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9, "lines.solid_capstyle": "round",
})

st.markdown(f"""
<style>
.block-container {{ padding-top: 4.2rem; max-width: 1280px; }}
.hero {{ background: linear-gradient(120deg, #0e3d7e 0%, #257de0 100%); color: #fff;
        border-radius: 16px; padding: 1.6rem 2rem; margin-bottom: 1.2rem; }}
.hero h1 {{ color: #fff; font-size: 2rem; margin: 0 0 .3rem 0; padding: 0; letter-spacing: -.01em; }}
.hero p {{ color: #dbe9fb; margin: 0; font-size: .98rem; }}
div[data-testid="stMetric"] {{ background: #f6f8fb; border: 1px solid {GRID}; border-radius: 12px;
        padding: .9rem 1.1rem; }}
div[data-testid="stMetricLabel"] p {{ color: {INK_2}; font-size: .82rem; }}
div[data-testid="stMetricValue"] {{ font-weight: 650; letter-spacing: -.01em; }}
button[data-baseweb="tab"] {{ font-size: 1rem; font-weight: 600; padding: .6rem 1.1rem; }}
div[data-testid="stForm"] {{ border: 1px solid {GRID}; border-radius: 14px; background: #fbfcfe; padding: 1.2rem 1.4rem; }}
.stButton > button, .stFormSubmitButton > button {{ border-radius: 10px; font-weight: 600; }}
.result {{ background: #f6f8fb; border: 1px solid {GRID}; border-left: 6px solid {BLUE};
        border-radius: 12px; padding: 1.1rem 1.5rem; margin: .8rem 0; }}
.result .lbl {{ color: {INK_2}; font-size: .85rem; }}
.result .val {{ font-size: 2.4rem; font-weight: 700; letter-spacing: -.02em; color: {INK}; line-height: 1.15; }}
.result .sub {{ color: {INK_2}; font-size: .9rem; margin-top: .2rem; }}
.key {{ display:inline-block; width:.8em; height:.8em; border-radius:50%; margin-right:.35em; vertical-align:-.05em; }}
h2, h3 {{ letter-spacing: -.01em; }}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────── графические помощники ─────────────────────────
def fmt_k(x, _=None) -> str:
    """Компактные подписи: 1 200 000 -> 1.2M."""
    a = abs(x)
    if a >= 1e6:
        return f"{x / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    if a >= 1e4:
        return f"{x / 1e3:.0f}K"
    if a >= 1e3:
        return f"{x / 1e3:.1f}".rstrip("0").rstrip(".") + "K"
    return f"{x:g}"


def new_fig(w: float = 6.2, h: float = 3.8):
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained")
    return fig, ax


def show(fig) -> None:
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)


def hbars(ax, labels, values, colors=BLUE, fmt=fmt_k, height: float = 0.58):
    """Тонкие горизонтальные столбцы, значение — на конце, текст не цветом серии."""
    y = np.arange(len(labels))
    ax.barh(y, values, height=height, color=colors)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    span = max(np.max(np.abs(values)), 1e-9)
    for yi, v in zip(y, values):
        ax.text(v + np.sign(v or 1) * span * 0.015, yi, fmt(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=INK_2)
    lo, hi = min(0, np.min(values)), max(0, np.max(values))
    ax.set_xlim(lo - (span * 0.14 if lo < 0 else 0), hi + span * 0.14)


# ───────────────────────────── загрузка ресурсов ─────────────────────────────
@st.cache_resource(show_spinner="Загружаю модель…")
def load_artifacts() -> dict:
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner="Читаю данные…")
def load_train() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["brand"] = df["name"].map(brand_of)
    df["age"] = df["year"].max() - df["year"]
    return df


# ───────────────────────────── препроцессинг ─────────────────────────────────
def brand_of(name) -> str:
    return str(name).strip().split()[0].title() if str(name).strip() else "Unknown"


def model_of(name) -> str:
    # В обучении model = второе слово названия БЕЗ изменения регистра.
    parts = str(name).strip().split()
    return parts[1] if len(parts) > 1 else "Unknown"


def _num(series: pd.Series) -> pd.Series:
    """'23.4 kmpl' -> 23.4; числа остаются числами."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+\.?\d*)", expand=False),
                         errors="coerce")


def _parse_torque(val):
    """'190Nm@ 2000rpm' / '22.4 kgm at 1750-2750rpm' -> (Nm, rpm)."""
    if pd.isna(val):
        return np.nan, np.nan
    s = str(val).lower().replace(",", "")
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", s)]
    if not nums:
        return np.nan, np.nan
    t, *rest = nums
    if "kgm" in s and "nm" not in s:
        t *= 9.80665
    return t, (rest[-1] if rest else np.nan)


def build_features(raw: pd.DataFrame, art: dict) -> pd.DataFrame:
    """Те же шаги, что в ноутбуке: парсинг → медианы → brand/model/year_sq → OHE."""
    df = raw.copy()
    for c in NUM_PARSE:
        df[c] = _num(df[c])

    if pd.api.types.is_numeric_dtype(df["torque"]):
        df["torque"] = df["torque"].astype(float)
        if "max_torque_rpm" not in df:
            df["max_torque_rpm"] = np.nan
    else:
        parsed = df["torque"].map(_parse_torque)
        df["torque"] = parsed.map(lambda t: t[0])
        rpm = parsed.map(lambda t: t[1])
        df["max_torque_rpm"] = rpm if "max_torque_rpm" not in df else df["max_torque_rpm"].fillna(rpm)

    for c in ("year", "km_driven", "seats"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c, med in art["medians"].items():
        if c in df:
            df[c] = df[c].fillna(med)

    df["model"] = df["name"].map(model_of)
    df["name"] = df["name"].map(brand_of)
    df["year_sq"] = df["year"] ** 2
    df["seats"] = df["seats"].round().astype(int)
    return df


def predict(raw: pd.DataFrame, art: dict) -> np.ndarray:
    df = build_features(raw, art)
    x = np.hstack([df[art["num_cols"]].to_numpy(float),
                   art["ohe"].transform(df[art["cat_cols"]])])
    return art["pipeline"].predict(x)


def coef_table(art: dict) -> pd.DataFrame:
    ridge = art["pipeline"].steps[-1][1]
    names = list(art["num_cols"]) + list(art["ohe"].get_feature_names_out(art["cat_cols"]))
    df = pd.DataFrame({"feature": names, "weight": np.ravel(ridge.coef_)})
    df["group"] = np.where(df["feature"].isin(art["num_cols"]), "Числовые", "Категориальные")
    df["abs"] = df["weight"].abs()
    return df.sort_values("abs", ascending=False).reset_index(drop=True)


def fmt_num(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


# ───────────────────────────── старт ─────────────────────────────────────────
try:
    art = load_artifacts()
    train = load_train()
except FileNotFoundError as e:
    st.error(f"Не найден файл: {e.filename}. Положите его рядом с app.py.")
    st.stop()

st.markdown(
    '<div class="hero"><h1>🚗 Оценка стоимости подержанного автомобиля</h1>'
    "<p>Ridge-регрессия с One-Hot кодированием марки и модели и квадратом года выпуска · "
    "цены в условных единицах</p></div>",
    unsafe_allow_html=True,
)

tab_eda, tab_pred, tab_w = st.tabs(["📊 EDA", "🔮 Предсказание", "⚖️ Веса модели"])


# ═════════════════════════════════ EDA ═══════════════════════════════════════
with tab_eda:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Объектов в выборке", f"{len(train):,}".replace(",", " "))
    k2.metric("Медианная цена", fmt_num(train["selling_price"].median()))
    k3.metric("Марок", train["brand"].nunique())
    k4.metric("Годы выпуска", f"{train['year'].min()}–{train['year'].max()}")

    with st.expander("Данные и описательные статистики"):
        shown = train.drop(columns=["brand", "age"])
        st.dataframe(shown.head(50), width="stretch")
        st.dataframe(shown.describe().T, width="stretch")

    num_cols = ["selling_price", "year", "km_driven", "mileage", "engine",
                "max_power", "torque", "max_torque_rpm", "seats"]
    cat_cols = ["fuel", "seller_type", "transmission", "owner", "brand"]

    st.subheader("Распределения")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        feat = st.selectbox("Числовой признак", num_cols, index=0)
        log_x = st.checkbox("Логарифмическая шкала по X", value=feat in ("selling_price", "km_driven"))
        vals = train[feat].astype(float)
        vals = vals[vals > 0] if log_x else vals
        bins = np.geomspace(vals.min(), vals.max(), 41) if log_x else 40
        fig, ax = new_fig()
        ax.hist(vals, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
        if log_x:
            ax.set_xscale("log")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        med = vals.median()
        ax.axvline(med, color=INK, lw=1.2)
        ax.annotate(f"медиана {fmt_k(med) if med >= 1000 else f'{med:.4g}'}", (med, 1), xycoords=("data", "axes fraction"),
                    xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=INK_2)
        if feat in ("selling_price", "km_driven"):
            ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
        ax.set_title(f"Распределение: {feat}")
        ax.set_ylabel("Количество"); ax.set_xlabel("")
        show(fig)
    with c2:
        cat = st.selectbox("Категориальный признак", cat_cols, index=0)
        counts = train[cat].value_counts().head(12)[::-1]
        fig, ax = new_fig()
        hbars(ax, counts.index.astype(str), counts.values,
              fmt=lambda v: f"{v:,.0f}".replace(",", " ") + f"  ({v / len(train):.0%})")
        ax.set_title(f"Количество объектов: {cat}" + (" · топ-12" if train[cat].nunique() > 12 else ""))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
        show(fig)

    st.subheader("Связь с ценой")
    c3, c4 = st.columns(2, gap="large")
    with c3:
        x_feat = st.selectbox("Признак по оси X", [c for c in num_cols if c != "selling_price"], index=0)
        hue = st.selectbox("Раскрасить точки по", ["—", "fuel", "transmission", "seller_type"], index=0)
        fig, ax = new_fig(6.2, 4.2)
        if hue == "—":
            ax.scatter(train[x_feat], train["selling_price"], s=14, alpha=0.4, color=BLUE, edgecolor="none")
        else:
            order = list(train[hue].value_counts().index)
            for k, g in enumerate(order):  # цвет закрепляется за значением по частоте (порядок фиксирован)
                color = SERIES[k] if k < len(SERIES) else "#9aa0a6"
                d = train[train[hue] == g]
                ax.scatter(d[x_feat], d["selling_price"], s=14, alpha=0.5, color=color, edgecolor="none", label=g)
            leg = ax.legend(loc="upper left", ncols=min(len(order), 4), markerscale=1.6, handletextpad=0.2)
            for h in leg.legend_handles:
                h.set_alpha(1)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
        if x_feat == "km_driven":
            ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
        ax.set_title(f"Цена vs {x_feat}")
        ax.set_xlabel(x_feat); ax.set_ylabel("Цена (лог. шкала)")
        show(fig)
    with c4:
        cat_b = st.selectbox("Категория для boxplot", ["fuel", "seller_type", "transmission", "owner"], index=0)
        order = list(train.groupby(cat_b)["selling_price"].median().sort_values().index)
        data = [train.loc[train[cat_b] == o, "selling_price"] for o in order]
        fig, ax = new_fig(6.2, 4.2)
        bp = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.5, showfliers=True,
                        medianprops=dict(color=INK, lw=1.6), whiskerprops=dict(color=INK_2, lw=1),
                        capprops=dict(color=INK_2, lw=1),
                        flierprops=dict(marker="o", markersize=2.5, markerfacecolor=INK_2,
                                        markeredgecolor="none", alpha=0.4))
        for p in bp["boxes"]:
            p.set(facecolor="#cce3fd", edgecolor=BLUE, linewidth=1.4)
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", rotation=18)
        ax.set_title(f"Цена по категориям: {cat_b}"); ax.set_ylabel("Цена (лог. шкала)")
        show(fig)

    c5, c6 = st.columns(2, gap="large")
    with c5:
        method = st.radio("Тип корреляции", ["pearson", "spearman"], horizontal=True)
        corr = train[num_cols].corr(method=method)
        fig, ax = new_fig(6.4, 5.4)
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        im = ax.imshow(np.ma.array(corr.to_numpy(), mask=mask), cmap=CMAP_DIV, vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
        ax.set_yticks(range(len(corr)), corr.columns)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for r in range(len(corr)):
            for c in range(r + 1):
                v = corr.iat[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if abs(v) > 0.6 else INK)
        ax.set_xticks(np.arange(-.5, len(corr)), minor=True); ax.set_yticks(np.arange(-.5, len(corr)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2); ax.tick_params(which="minor", length=0)
        cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02); cb.outline.set_visible(False)
        ax.set_title(f"Корреляция ({method})")
        show(fig)
    with c6:
        top_n = st.slider("Сколько марок показать", 5, 30, 15)
        g = (train.groupby("brand")["selling_price"].agg(["median", "size"])
             .query("size >= 5").sort_values("median", ascending=False).head(top_n)[::-1])
        fig, ax = new_fig(6.4, max(3.8, 0.28 * len(g) + 1.4))
        hbars(ax, g.index, g["median"].to_numpy(), height=0.6)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
        ax.set_title("Медианная цена по маркам (≥ 5 объектов)")
        show(fig)

    year_med = train.groupby("year")["selling_price"].median()
    fig, ax = new_fig(12.4, 3.4)
    ax.plot(year_med.index, year_med.values, color=BLUE, lw=2, solid_joinstyle="round")
    ax.scatter(year_med.index[-1], year_med.values[-1], s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.annotate(fmt_k(year_med.values[-1]), (year_med.index[-1], year_med.values[-1]),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK_2)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.grid(axis="x", visible=False)
    ax.set_xlim(year_med.index.min() - 0.5, year_med.index.max() + 1.5)
    ax.set_title("Медианная цена по году выпуска")
    show(fig)


# ═══════════════════════════════ ПРЕДСКАЗАНИЕ ════════════════════════════════
def result_card(price: float, extra: str = "") -> None:
    st.markdown(f'<div class="result"><div class="lbl">Предсказанная стоимость</div>'
                f'<div class="val">{fmt_num(price)}</div><div class="sub">{extra}</div></div>',
                unsafe_allow_html=True)


with tab_pred:
    mode = st.radio("Способ ввода", ["✍️ Ввести признаки вручную", "📁 Загрузить CSV"], horizontal=True)

    if mode.startswith("✍️"):
        brands = sorted(train["brand"].unique())
        with st.form("manual"):
            a, b, c = st.columns(3)
            brand = a.selectbox("Марка", brands, index=brands.index("Maruti") if "Maruti" in brands else 0)
            models = sorted({model_of(n) for n in train.loc[train["brand"] == brand, "name"]})
            model_name = b.selectbox("Модель", models)
            year = c.number_input("Год выпуска", 1990, 2025, 2015, step=1)

            a, b, c = st.columns(3)
            km = a.number_input("Пробег, км", 0, 3_000_000, 70_000, step=1000)
            fuel = b.selectbox("Топливо", list(train["fuel"].value_counts().index))
            trans = c.selectbox("КПП", list(train["transmission"].value_counts().index))

            a, b, c = st.columns(3)
            seller = a.selectbox("Продавец", list(train["seller_type"].value_counts().index))
            owner = b.selectbox("Владелец", list(train["owner"].value_counts().index))
            seats_opts = sorted(train["seats"].unique())
            seats = c.selectbox("Мест", seats_opts, index=seats_opts.index(5))

            a, b, c = st.columns(3)
            mileage = a.number_input("Расход, kmpl", 0.0, 50.0, float(round(train["mileage"].median(), 1)), step=0.1)
            engine = b.number_input("Объём двигателя, cc", 500, 6000, int(train["engine"].median()), step=10)
            power = c.number_input("Мощность, bhp", 20.0, 700.0, float(round(train["max_power"].median(), 1)), step=1.0)

            a, b, _ = st.columns(3)
            torque = a.number_input("Крутящий момент, Nm", 0.0, 1500.0, float(round(train["torque"].median(), 1)), step=5.0)
            rpm = b.number_input("Обороты макс. момента, rpm", 0, 10000, int(train["max_torque_rpm"].median()), step=100)
            submit = st.form_submit_button("Оценить стоимость", type="primary")

        if submit:
            row = pd.DataFrame([{
                "name": f"{brand} {model_name}", "year": year, "km_driven": km, "fuel": fuel,
                "seller_type": seller, "transmission": trans, "owner": owner, "mileage": mileage,
                "engine": engine, "max_power": power, "torque": torque, "seats": seats,
                "max_torque_rpm": rpm,
            }])
            price = float(predict(row, art)[0])
            peers = train.loc[train["brand"] == brand, "selling_price"]
            if price <= 0:
                st.warning("Линейная модель вышла за пределы разумных значений для таких признаков — "
                           "проверьте ввод (например, слишком старый автомобиль с большим пробегом).")
            else:
                sub = (f"Для сравнения: {len(peers)} авто марки {brand} в выборке, медиана {fmt_num(peers.median())}"
                       if len(peers) >= 5 else "")
                result_card(price, sub)
                if len(peers) >= 5:
                    fig, ax = new_fig(9, 2.8)
                    ax.hist(peers, bins=np.geomspace(max(peers.min(), 1), peers.max(), 31),
                            color="#9dc8f7", edgecolor=SURFACE, linewidth=0.8)
                    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
                    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
                    ax.axvline(price, color=ORANGE, lw=2.2)
                    ax.annotate(f"ваш прогноз {fmt_k(price)}", (price, 1), xycoords=("data", "axes fraction"),
                                xytext=(6, -12), textcoords="offset points", fontsize=9, color=INK)
                    ax.axvline(peers.median(), color=INK_2, lw=1.2)
                    ax.annotate(f"медиана марки {fmt_k(peers.median())}", (peers.median(), 1),
                                xycoords=("data", "axes fraction"), xytext=(-6, -12), ha="right",
                                textcoords="offset points", fontsize=8.5, color=INK_2)
                    ax.set_title(f"Где прогноз на фоне цен марки {brand}")
                    ax.set_ylabel("Количество"); ax.grid(axis="x", visible=False)
                    show(fig)

    else:
        st.markdown(
            "CSV должен содержать колонки: `" + "`, `".join(RAW_COLUMNS) + "` "
            "(опционально `max_torque_rpm`, `selling_price`). Допустим и «сырой» формат: "
            "`mileage` = `23.4 kmpl`, `torque` = `190Nm@ 2000rpm`. "
            "Пропуски заполняются медианами обучающей выборки."
        )
        sample = train[RAW_COLUMNS + ["max_torque_rpm"]].head(5)
        st.download_button("⬇️ Скачать пример CSV", sample.to_csv(index=False).encode(),
                           "example_cars.csv", "text/csv")
        up = st.file_uploader("CSV-файл с признаками", type=["csv"])

        if up is not None:
            try:
                raw = pd.read_csv(up)
            except Exception as e:  # noqa: BLE001
                st.error(f"Не удалось прочитать CSV: {e}")
                st.stop()

            missing = [c for c in RAW_COLUMNS if c not in raw.columns]
            if missing:
                st.error("В файле нет обязательных колонок: " + ", ".join(missing))
            else:
                try:
                    preds = predict(raw, art)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Ошибка при расчёте предсказаний: {e}")
                    st.stop()
                out = raw.copy()
                out["predicted_price"] = np.round(preds).astype(int)
                st.success(f"Готово: предсказано {len(out)} объектов.")
                st.dataframe(out, width="stretch")
                st.download_button("⬇️ Скачать результат", out.to_csv(index=False).encode(),
                                   "predictions.csv", "text/csv")

                if "selling_price" in raw.columns and raw["selling_price"].notna().all():
                    y = raw["selling_price"].to_numpy(float)
                    r2 = 1 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2) if len(y) > 1 else np.nan
                    hit = np.mean(np.abs(preds - y) / y <= 0.1)
                    m1, m2 = st.columns(2)
                    m1.metric("R²", f"{r2:.3f}")
                    m2.metric("Доля прогнозов в пределах ±10%", f"{hit:.1%}")
                    fig, ax = new_fig(5.6, 5.2)
                    ax.scatter(y, preds, s=16, alpha=0.5, color=BLUE, edgecolor="none")
                    lim = [min(y.min(), preds.min()), max(y.max(), preds.max())]
                    ax.plot(lim, lim, color=INK_2, lw=1.2)
                    ax.annotate("идеальный прогноз", (lim[1], lim[1]), xytext=(-6, -14),
                                textcoords="offset points", ha="right", fontsize=8.5, color=INK_2)
                    for ax_ in (ax.xaxis, ax.yaxis):
                        ax_.set_major_formatter(plt.FuncFormatter(fmt_k))
                    ax.set_xlabel("Фактическая цена"); ax.set_ylabel("Предсказанная цена")
                    ax.set_title("Факт vs прогноз")
                    show(fig)
                elif len(out) > 1:
                    fig, ax = new_fig(6.2, 3.2)
                    ax.hist(out["predicted_price"], bins=30, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
                    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
                    ax.set_title("Распределение предсказанных цен"); ax.set_ylabel("Количество")
                    show(fig)


# ═══════════════════════════════ ВЕСА МОДЕЛИ ═════════════════════════════════
with tab_w:
    ridge = art["pipeline"].steps[-1][1]
    w = coef_table(art)
    m1, m2, m3 = st.columns(3)
    m1.metric("Модель", f"Ridge, α = {ridge.alpha:.0f}")
    m2.metric("Количество весов", len(w))
    m3.metric("Свободный член", fmt_num(ridge.intercept_))
    st.markdown(
        "Признаки стандартизованы (`StandardScaler`), поэтому веса сопоставимы: вес — изменение цены "
        "при росте признака на 1 σ. "
        f'<span class="key" style="background:{BLUE}"></span>повышает цену · '
        f'<span class="key" style="background:{RED}"></span>понижает цену.',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2, gap="large")
    group = c1.radio("Какие признаки показать", ["Все", "Числовые", "Категориальные"], horizontal=True)
    top = c2.slider("Сколько признаков (по модулю веса)", 5, 50, 20)

    view = (w if group == "Все" else w[w["group"] == group]).head(top).iloc[::-1]
    fig, ax = new_fig(10.5, max(3.6, 0.3 * len(view) + 1.4))
    hbars(ax, view["feature"], view["weight"].to_numpy(),
          colors=np.where(view["weight"] >= 0, BLUE, RED), height=0.62)
    ax.axvline(0, color=INK_2, lw=1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.set_xlabel("Вес (коэффициент Ridge) на 1σ")
    ax.set_title(f"Топ-{len(view)} признаков по модулю веса — {group.lower()}")
    show(fig)

    num_w = w[w["group"] == "Числовые"].sort_values("weight")
    fig, ax = new_fig(10.5, 3.6)
    hbars(ax, num_w["feature"], num_w["weight"].to_numpy(),
          colors=np.where(num_w["weight"] >= 0, BLUE, RED), height=0.6)
    ax.axvline(0, color=INK_2, lw=1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_k))
    ax.set_title("Веса числовых признаков")
    show(fig)
    st.caption("`year` и `year_sq` сильно коррелируют, поэтому их веса по отдельности интерпретировать "
               "нельзя — важен совместный эффект. Имена вида `model_X`, `name_X` — one-hot категории.")

    with st.expander("Таблица всех весов"):
        st.dataframe(w[["feature", "group", "weight"]].rename(columns={"weight": "вес"}),
                     width="stretch", height=400)

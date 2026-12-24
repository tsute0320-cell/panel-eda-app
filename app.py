import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os
from matplotlib import font_manager as fm

def setup_japanese_font():
    # クラウド（Linux）側：インストール済み日本語フォントを直接登録
    search_dir = "/usr/share/fonts"
    candidates = []
    if os.path.exists(search_dir):
        for root, _, files in os.walk(search_dir):
            for f in files:
                fl = f.lower()
                if fl.endswith((".ttf", ".otf", ".ttc")) and any(
                    k in fl for k in ["ipag", "ipaexg", "notosanscjk", "notosansjp", "vlgothic"]
                ):
                    candidates.append(os.path.join(root, f))

    candidates.sort(
        key=lambda p: (
            0 if "ipagp" in os.path.basename(p).lower()
            else (1 if "ipa" in os.path.basename(p).lower() else 2),
            p,
        )
    )

    for path in candidates:
        try:
            fm.fontManager.addfont(path)
            font_name = fm.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = font_name
            plt.rcParams["axes.unicode_minus"] = False
            return font_name
        except Exception:
            continue

    # ローカル（Windows / Mac）用フォールバック
    plt.rcParams["font.family"] = [
        "Meiryo", "Yu Gothic", "MS Gothic", "Hiragino Sans", "sans-serif"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return None

loaded_font = setup_japanese_font()



st.set_page_config(page_title="Panel EDA Checker", layout="wide")
st.title("パネルデータ探索・チェックツール")

st.sidebar.caption(f"グラフフォント: {loaded_font}")

# --- サイドバー：読み込み・キー設定 ---
st.sidebar.header("1. データ読み込み")
uploaded_file = st.sidebar.file_uploader("CSVファイルを選択", type=["csv"])
encoding = st.sidebar.selectbox("文字コード", ["utf-8-sig", "utf-8", "cp932"])

if uploaded_file is None:
    st.info("左のサイドバーからパネルデータのCSVをアップロードしてください。")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file, encoding=encoding)
except UnicodeDecodeError:
    st.error("文字コードが合わない可能性があります。左の「文字コード」を切り替えてみてください。")
    st.stop()

cols = raw_df.columns.tolist()
if len(cols) < 2:
    st.error("ID列と時間列として少なくとも2列以上必要です。")
    st.stop()

st.sidebar.header("2. パネル設定")
id_col = st.sidebar.selectbox("ID列（個体）", cols, index=0)
time_col = st.sidebar.selectbox("時間列（年・期など）", cols, index=1)

work_df = raw_df.copy()

# 数値の時間列なら期間スライダーを表示
if pd.api.types.is_numeric_dtype(work_df[time_col]):
    t_vals = sorted(work_df[time_col].dropna().unique().tolist())
    if len(t_vals) >= 2:
        t_start, t_end = st.sidebar.select_slider(
            "対象期間", options=t_vals, value=(t_vals[0], t_vals[-1])
        )
        work_df = work_df[(work_df[time_col] >= t_start) & (work_df[time_col] <= t_end)]

# 任意：カテゴリ列による簡易フィルタ（特定の区分を除外したいときなど）
cat_cols = [
    c for c in work_df.columns
    if c not in {id_col, time_col} and work_df[c].nunique(dropna=True) <= 20
]
with st.sidebar.expander("3. 属性フィルタ（任意）"):
    filter_col = st.selectbox("絞り込みに使う列", ["なし"] + cat_cols)
    if filter_col != "なし":
        opts = sorted(work_df[filter_col].dropna().unique().tolist(), key=str)
        selected_vals = st.multiselect("残す値", opts, default=opts)
        work_df = work_df[work_df[filter_col].isin(selected_vals)]

only_balanced = st.sidebar.checkbox("バランスドパネルのみに絞る", value=False)
if only_balanced and not work_df.empty:
    all_t = work_df[time_col].nunique(dropna=True)
    counts = work_df.groupby(id_col)[time_col].nunique(dropna=True)
    valid_ids = counts[counts == all_t].index
    work_df = work_df[work_df[id_col].isin(valid_ids)]

if work_df.empty:
    st.warning("フィルタ条件に一致するデータがありません。")
    st.stop()

# --- タブ構成 ---
tab1, tab2, tab3, tab4 = st.tabs([
    "構造チェック", "欠損ヒートマップ", "統計量（Within/Between）", "分布・遷移"
])

# === タブ1：構造チェック ===
with tab1:
    n_key_na = int(work_df[[id_col, time_col]].isna().any(axis=1).sum())
    dup_mask = work_df.duplicated(subset=[id_col, time_col], keep=False)
    n_dups = int(dup_mask.sum())

    n_ids = int(work_df[id_col].nunique(dropna=True))
    n_times = int(work_df[time_col].nunique(dropna=True))
    n_unique_pairs = len(work_df.dropna(subset=[id_col, time_col]).drop_duplicates(subset=[id_col, time_col]))
    expected = n_ids * n_times
    fill_rate = (n_unique_pairs / expected * 100) if expected > 0 else 0.0
    is_balanced = (n_dups == 0) and (n_key_na == 0) and (n_unique_pairs == expected)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("行数", f"{len(work_df):,}")
    c2.metric("ユニークID数", f"{n_ids:,}")
    c3.metric("期間数", f"{n_times:,}")
    c4.metric("充填率", f"{fill_rate:.1f}%")
    c5.metric("パネル判定", "バランス" if is_balanced else "アンバランス/要確認")

    if n_key_na > 0:
        st.warning(f"ID列または時間列に欠損がある行が {n_key_na:,} 件あります。")

    if n_dups > 0:
        st.error(f"キー重複 `(ID, 時間)` が {n_dups:,} 行あります。")
        st.dataframe(work_df[dup_mask].sort_values([id_col, time_col]).head(100))
    else:
        st.success("キー重複はありません。")

    id_counts = work_df.groupby(id_col)[time_col].nunique(dropna=True)
    missing_ids = id_counts[id_counts < n_times].sort_values()
    if len(missing_ids) > 0:
        st.subheader(f"観測期間が欠けているID（{len(missing_ids):,} 件）")
        st.dataframe(
            missing_ids.rename("観測期間数").reset_index().assign(欠損期間数=lambda d: n_times - d["観測期間数"])
        )

# === タブ2：欠損ヒートマップ ===
with tab2:
    check_cols = [c for c in work_df.columns if c != time_col]
    miss_by_time = (
        work_df[check_cols].isna().groupby(work_df[time_col]).mean().T * 100
    )
    st.subheader("変数 × 時点ごとの欠損率（%）")
    fig_h = max(3.5, miss_by_time.shape[0] * 0.35)
    fig_w = max(8, miss_by_time.shape[1] * 0.55)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        miss_by_time, vmin=0, vmax=100, cmap="YlOrRd",
        annot=(miss_by_time.shape[0] <= 20 and miss_by_time.shape[1] <= 25),
        fmt=".0f", ax=ax
    )
    ax.set_xlabel(time_col)
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)
    plt.close(fig)

# === タブ3：基礎統計量（Overall / Between / Within） ===
with tab3:
    num_cols = [
        c for c in work_df.select_dtypes(include="number").columns
        if c not in {id_col, time_col}
    ]
    rows = []
    for c in num_cols:
        s = work_df[[id_col, c]].dropna()
        if s.empty:
            continue
        overall_mean = s[c].mean()
        between_sd = s.groupby(id_col)[c].mean().std()
        within_vals = s[c] - s.groupby(id_col)[c].transform("mean") + overall_mean
        rows.append({
            "変数": c,
            "欠損率(%)": round(work_df[c].isna().mean() * 100, 1),
            "平均": round(overall_mean, 3),
            "全体SD": round(s[c].std(), 3),
            "Between SD": round(between_sd, 3),
            "Within SD": round(within_vals.std(), 3),
            "最小": round(s[c].min(), 3),
            "最大": round(s[c].max(), 3),
        })
    st.caption("※ Between / Within SD は探索用の簡易算出値（`pandas.std()` ベース）です。")
    st.dataframe(pd.DataFrame(rows))

# === タブ4：時点別分布・状態遷移チェック ===
with tab4:
    st.subheader("時点別の分布推移")
    if num_cols:
        target_var = st.selectbox("確認する数値変数", num_cols)
        plot_type = st.radio("表示形式", ["箱ひげ図", "平均・中央値・四分位範囲"], horizontal=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        if plot_type == "箱ひげ図":
            sns.boxplot(data=work_df, x=time_col, y=target_var, ax=ax)
        else:
            agg = work_df.groupby(time_col)[target_var].agg(
                mean="mean",
                median="median",
                q25=lambda x: x.quantile(0.25),
                q75=lambda x: x.quantile(0.75),
            ).reset_index()
            x_idx = np.arange(len(agg))
            ax.fill_between(x_idx, agg["q25"], agg["q75"], alpha=0.2, label="IQR (25-75%)")
            ax.plot(x_idx, agg["mean"], marker="o", label="Mean")
            ax.plot(x_idx, agg["median"], marker="s", linestyle="--", label="Median")
            ax.set_xticks(x_idx)
            ax.set_xticklabels(agg[time_col].astype(str))
            ax.legend()
        ax.set_xlabel(time_col)
        ax.set_ylabel(target_var)
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("状態変数（ダミー・区分）の遷移チェック")
    if cat_cols:
        status_col = st.selectbox("遷移を確認する列（ユニーク値20以下）", cat_cols)
        tdf = work_df[[id_col, time_col, status_col]].dropna().sort_values([id_col, time_col])
        tdf["_prev"] = tdf.groupby(id_col)[status_col].shift(1)
        changed = tdf[tdf["_prev"].notna() & (tdf[status_col] != tdf["_prev"])].copy()
        if changed.empty:
            st.info("観測期間内で値が変わったIDはありません。")
        else:
            changed["遷移"] = changed["_prev"].astype(str) + " → " + changed[status_col].astype(str)
            st.dataframe(pd.crosstab(changed[time_col], changed["遷移"]))
            with st.expander(f"遷移が起きた行の一覧（{len(changed):,} 件）"):
                st.dataframe(changed[[id_col, time_col, "_prev", status_col]])
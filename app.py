import io
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="TCAD ML Surrogate",
    page_icon="TCAD",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
TARGET_COLUMN = "ID"
PREFERRED_FEATURES = ["VGS", "VDS", "L", "W", "tox", "Sub_dop", "Src_dop", "Drn_dop", "Temp", "Nd_Na"]
GROUP_COLUMNS = ["L", "W", "tox", "Sub_dop", "Src_dop", "Drn_dop", "Temp"]
CURRENT_EPS = 1e-30
COLUMN_ALIASES = {
    "Gate Voltage": "VGS",
    "Drain Voltage": "VDS",
    "Drain Current": "ID",
    "Source Current": "IS",
    "Gate Current": "IG",
    "Substrate Current": "IB",
}


def scientific(value):
    if pd.isna(value):
        return "NA"
    if isinstance(value, (int, float, np.number)):
        return f"{float(value):.4e}"
    return str(value)


def normalize_columns(df):
    renamed = df.rename(columns={old: new for old, new in COLUMN_ALIASES.items() if old in df.columns})
    renamed.columns = renamed.columns.astype(str).str.strip()
    return renamed


@st.cache_data(show_spinner=False, ttl=5)
def list_data_files():
    files = sorted(ROOT.glob("*.xlsx")) + sorted(ROOT.glob("*.csv"))
    compatible = []
    for file in files:
        try:
            if file.suffix.lower() == ".csv":
                sample = pd.read_csv(file, nrows=5)
            else:
                sample = pd.read_excel(file, nrows=5)
            sample = normalize_columns(sample)
            numeric_cols = sample.apply(pd.to_numeric, errors="coerce").columns
            if TARGET_COLUMN in sample.columns and len(numeric_cols) >= 2:
                compatible.append(file.name)
        except Exception:
            continue
    return compatible


@st.cache_data(show_spinner=False, ttl=5)
def list_project_files():
    extensions = {".pdf", ".docx", ".pptx", ".ipynb", ".pkl", ".xlsx", ".csv"}
    files = [
        file
        for file in ROOT.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    ]
    rows = []
    for file in sorted(files, key=lambda path: path.stat().st_mtime, reverse=True):
        stat = file.stat()
        rows.append(
            {
                "File": file.name,
                "Type": file.suffix.lower(),
                "Size MB": round(stat.st_size / (1024 * 1024), 2),
                "Modified": pd.to_datetime(stat.st_mtime, unit="s"),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False, ttl=5)
def load_dataset(filename):
    path = ROOT / filename
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    return normalize_columns(df)


def numeric_dataset(df):
    numeric = df.copy()
    for col in numeric.columns:
        numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    return numeric


def available_features(df):
    return [col for col in PREFERRED_FEATURES if col in df.columns and col != TARGET_COLUMN]


def default_features(df):
    preferred = [col for col in available_features(df) if df[col].notna().any()]
    if preferred:
        return preferred
    return [col for col in df.select_dtypes(include=np.number).columns if col != TARGET_COLUMN]


def clean_training_frame(df, features):
    frame = df[features + [TARGET_COLUMN]].copy()
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def calculate_metrics(y_true, y_pred):
    y_true = np.clip(np.abs(y_true), CURRENT_EPS, None)
    y_pred = np.clip(np.abs(y_pred), CURRENT_EPS, None)
    return {
        "R-square": r2_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else np.nan,
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def normalize_metric_columns(metrics):
    metrics = metrics.copy()
    rename_map = {
        "R2": "R-square",
        "Current RMSE": "RMSE",
        "Log RMSE (dec)": "Log RMSE",
    }
    metrics = metrics.rename(columns={old: new for old, new in rename_map.items() if old in metrics.columns})
    if "RMSE" not in metrics.columns and "Current MAE" in metrics.columns:
        metrics["RMSE"] = metrics["Current MAE"]
    if "R-square" not in metrics.columns:
        metrics["R-square"] = np.nan
    if "RMSE" not in metrics.columns:
        metrics["RMSE"] = np.nan
    return metrics[[col for col in ["Model", "R-square", "RMSE"] if col in metrics.columns]]


@st.cache_resource(show_spinner=False)
def train_models(filename, features, test_size):
    df = load_dataset(filename)
    frame = clean_training_frame(df, list(features))
    if frame.shape[0] < 5:
        raise ValueError("Need at least 5 valid numeric rows with the selected feature and target columns.")

    X = frame[list(features)]
    y = np.clip(np.abs(frame[TARGET_COLUMN]), CURRENT_EPS, None)
    split_size = min(max(test_size, 0.1), 0.5)

    if frame.shape[0] >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=split_size, random_state=42
        )
    else:
        X_train, X_test, y_train, y_test = X, X, y, y

    lr = make_pipeline(StandardScaler(), LinearRegression())
    lr.fit(X_train, np.log10(y_train))

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    param_grid = {
        "n_estimators": [200, 300],
        "max_depth": [None],
        "min_samples_leaf": [1],
        "max_features": [1.0],
    }

    lr_pred = np.clip(10 ** lr.predict(X_test), CURRENT_EPS, None)
    rf_pred = np.clip(rf.predict(X_test), CURRENT_EPS, None)

    best_rmse = np.inf
    rf_gs = None
    rf_gs_pred = None
    gs_params = None
    for params in ParameterGrid(param_grid):
        candidate = RandomForestRegressor(random_state=42, **params)
        candidate.fit(X_train, y_train)
        candidate_pred = np.clip(candidate.predict(X_test), CURRENT_EPS, None)
        candidate_rmse = np.sqrt(mean_squared_error(y_test, candidate_pred))
        if candidate_rmse < best_rmse:
            best_rmse = candidate_rmse
            rf_gs = candidate
            rf_gs_pred = candidate_pred
            gs_params = params

    metrics = pd.DataFrame(
        [
            {"Model": "LR", **calculate_metrics(y_test, lr_pred)},
            {"Model": "RF", **calculate_metrics(y_test, rf_pred)},
            {"Model": "RF with GS", **calculate_metrics(y_test, rf_gs_pred)},
        ]
    )
    metrics = normalize_metric_columns(metrics)

    return {
        "frame": frame,
        "features": list(features),
        "lr": lr,
        "rf": rf,
        "rf_gs": rf_gs,
        "gs_params": gs_params,
        "metrics": metrics,
        "test_rows": len(X_test),
    }


def extract_parameters(df):
    numeric = numeric_dataset(df)
    needed = {"VGS", "ID"}
    if not needed.issubset(numeric.columns):
        return pd.DataFrame()

    group_cols = [col for col in GROUP_COLUMNS if col in numeric.columns]
    if not group_cols:
        numeric["_Config"] = "Dataset"
        group_cols = ["_Config"]

    rows = []
    for config, group in numeric.groupby(group_cols, dropna=False):
        group = group.sort_values("VGS")
        vgs = group["VGS"].to_numpy(dtype=float)
        current = np.abs(group["ID"].to_numpy(dtype=float))
        valid = np.isfinite(vgs) & np.isfinite(current)
        vgs = vgs[valid]
        current = current[valid]
        if len(vgs) < 2:
            continue

        vt = threshold_voltage(vgs, current)
        gm_max = transconductance(vgs, current)
        ss = subthreshold_swing(vgs, current, vt)
        ioff = float(current[np.argmin(vgs)])
        ion = float(current[np.argmax(vgs)])
        ratio = ion / ioff if ioff > 1e-30 else np.inf

        if isinstance(config, tuple):
            config_values = config
        else:
            config_values = (config,)

        row = {
            "Config": "_".join(f"{col}{scientific(val)}" for col, val in zip(group_cols, config_values)),
            "Vt (V)": vt,
            "Gm max (A/V)": gm_max,
            "SS (mV/dec)": ss,
            "Ioff (A)": ioff,
            "Ion (A)": ion,
            "Ion/Ioff": ratio,
            "Points": len(vgs),
        }
        for col, val in zip(group_cols, config_values):
            if col != "_Config":
                row[col] = val
        rows.append(row)

    return pd.DataFrame(rows)


def threshold_voltage(vgs, current, ith=1e-8):
    idx = np.where(current >= ith)[0]
    if len(idx) == 0:
        return np.nan
    first = idx[0]
    if first == 0:
        return float(vgs[0])
    x1, y1 = vgs[first - 1], current[first - 1]
    x2, y2 = vgs[first], current[first]
    if y2 == y1:
        return float(x2)
    return float(x1 + (ith - y1) * (x2 - x1) / (y2 - y1))


def transconductance(vgs, current):
    if len(vgs) < 3:
        return np.nan
    order = np.argsort(vgs)
    v_sorted = vgs[order]
    i_sorted = current[order]
    unique_v, unique_idx = np.unique(v_sorted, return_index=True)
    if len(unique_v) < 3:
        return np.nan
    return float(np.nanmax(np.gradient(i_sorted[unique_idx], unique_v)))


def subthreshold_swing(vgs, current, vt):
    if pd.isna(vt):
        return np.nan
    mask = (vgs < vt) & (current > 1e-30)
    if np.sum(mask) < 3:
        return np.nan
    x = np.log10(current[mask])
    y = vgs[mask]
    design = np.column_stack([x, np.ones_like(x)])
    slope = np.linalg.lstsq(design, y, rcond=None)[0][0]
    return float(slope * 1000)


def dataset_quality(df, features):
    numeric = numeric_dataset(df)
    rows = []
    for col in features + ([TARGET_COLUMN] if TARGET_COLUMN in df.columns else []):
        values = numeric[col] if col in numeric.columns else pd.Series(dtype=float)
        rows.append(
            {
                "Column": col,
                "Missing": int(values.isna().sum()),
                "Zeros": int((values == 0).sum()),
                "Min": values.min(),
                "Max": values.max(),
                "Unique": int(values.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def prediction_uncertainty(model, row):
    row_values = row.to_numpy()
    tree_predictions = np.clip(
        np.array([tree.predict(row_values)[0] for tree in model.estimators_]),
        CURRENT_EPS,
        None,
    )
    mean = float(np.mean(tree_predictions))
    lower = float(np.percentile(tree_predictions, 15))
    upper = float(np.percentile(tree_predictions, 85))
    return {
        "mean": mean,
        "lower": lower,
        "upper": upper,
        "std": float(np.std(tree_predictions)),
    }


def summarize_result(metrics, parameters, quality):
    best = metrics.sort_values("RMSE").iloc[0]
    notes = [
        f"Best model: {best['Model']} with RMSE {best['RMSE']:.3e}.",
    ]

    if not parameters.empty:
        row = parameters.iloc[0]
        notes.append(
            f"Extracted Vt is {row['Vt (V)']:.3g} V and Ion/Ioff is {scientific(row['Ion/Ioff'])}."
        )

    if quality["Missing"].sum() == 0:
        notes.append("No missing values were found in the selected training columns.")
    else:
        notes.append("Some selected columns contain missing values; invalid rows are removed before training.")

    return " ".join(notes)


def model_explanation(metrics):
    best = metrics.sort_values("RMSE").iloc[0]
    return (
        f"The best model for this dataset is {best['Model']}. "
        "R-square closer to 1 means the model follows the TCAD data better. "
        "RMSE closer to 0 means the current prediction error is lower. "
        "GS means Grid Search, which tunes Random Forest settings and keeps the best-performing candidate. "
        "In the Actual vs Predicted plot, points close to the dashed line are good predictions; "
        "points far from the line show where the model is weak."
    )


def make_report_bytes(parameters, metrics, quality):
    def excel_safe(df):
        return df.replace([np.inf, -np.inf], ["Infinity", "-Infinity"])

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        excel_safe(parameters).to_excel(writer, sheet_name="Device Parameters", index=False)
        excel_safe(metrics).to_excel(writer, sheet_name="Model Metrics", index=False)
        excel_safe(quality).to_excel(writer, sheet_name="Dataset Quality", index=False)
    return buffer.getvalue()


def try_load_pickle_model(model_file):
    path = ROOT / model_file
    try:
        with path.open("rb") as handle:
            return pickle.load(handle), None
    except Exception as exc:
        return None, str(exc)


def build_input_values(frame, features):
    values = {}
    cols = st.columns(3)
    for index, feature in enumerate(features):
        series = frame[feature].dropna().astype(float)
        min_value = float(series.min())
        max_value = float(series.max())
        median = float(series.median())
        unique_values = sorted(series.unique())

        with cols[index % 3]:
            if len(unique_values) <= 8:
                values[feature] = st.selectbox(
                    feature,
                    options=unique_values,
                    index=min(range(len(unique_values)), key=lambda i: abs(unique_values[i] - median)),
                    format_func=scientific,
                )
            else:
                values[feature] = st.number_input(
                    feature,
                    min_value=min_value,
                    max_value=max_value,
                    value=median,
                    format="%.6e",
                )
    return values


def plot_iv_curve(bundle, base_values, sweep_feature):
    frame = bundle["frame"]
    features = bundle["features"]
    series = frame[sweep_feature].dropna().astype(float)
    sweep = np.linspace(float(series.min()), float(series.max()), 160)

    rows = []
    for value in sweep:
        row = base_values.copy()
        row[sweep_feature] = value
        rows.append(row)

    curve = pd.DataFrame(rows)[features]
    lr_pred = np.clip(10 ** bundle["lr"].predict(curve), CURRENT_EPS, None)
    rf_pred = np.clip(bundle["rf"].predict(curve), CURRENT_EPS, None)
    rf_gs_pred = np.clip(bundle["rf_gs"].predict(curve), CURRENT_EPS, None)
    curve_values = curve.to_numpy()
    tree_predictions = np.clip(
        np.array([tree.predict(curve_values) for tree in bundle["rf_gs"].estimators_]),
        CURRENT_EPS,
        None,
    )
    lower = np.percentile(tree_predictions, 15, axis=0)
    upper = np.percentile(tree_predictions, 85, axis=0)

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    ax.plot(sweep, lr_pred, label="LR", linewidth=2.0, color="#f97316", linestyle="--")
    ax.plot(sweep, rf_pred, label="RF", linewidth=2.2, color="#2563eb")
    ax.plot(sweep, rf_gs_pred, label="RF with GS", linewidth=2.8, color="#16a34a")
    ax.fill_between(
        sweep,
        np.clip(lower, CURRENT_EPS, None),
        np.clip(upper, CURRENT_EPS, None),
        alpha=0.16,
        color="#16a34a",
        label="RF with GS uncertainty",
    )

    plotted_values = [lr_pred, rf_pred, rf_gs_pred, lower, upper]
    if sweep_feature in frame.columns:
        sample = frame[[sweep_feature, TARGET_COLUMN]].dropna()
        if len(sample) <= 2000:
            sample_current = np.clip(np.abs(sample[TARGET_COLUMN]), CURRENT_EPS, None)
            plotted_values.append(sample_current.to_numpy())
            ax.scatter(
                sample[sweep_feature],
                sample_current,
                s=32,
                alpha=0.8,
                color="#111827",
                label="TCAD samples",
                zorder=3,
            )

    all_positive = np.concatenate([np.asarray(values, dtype=float).ravel() for values in plotted_values])
    all_positive = all_positive[np.isfinite(all_positive) & (all_positive > 0)]
    if len(all_positive):
        y_min = 10 ** np.floor(np.log10(all_positive.min()))
        y_max = 10 ** np.ceil(np.log10(all_positive.max()))
        ax.set_ylim(max(y_min / 2, CURRENT_EPS), y_max * 2)

    ax.set_title(f"I-D sweep versus {sweep_feature}", pad=14, fontsize=13)
    ax.set_xlabel(f"{sweep_feature}", fontsize=11)
    ax.set_ylabel("Drain current ID (A)", fontsize=11)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:.0e}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="major", alpha=0.22)
    ax.grid(True, which="minor", alpha=0.08)
    ax.legend(frameon=True, loc="lower right", fontsize=9)
    ax.text(
        0.02,
        0.95,
        "Low VGS: leakage/off region",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color="#374151",
        bbox={"facecolor": "white", "alpha": 0.76, "edgecolor": "#d1d5db", "boxstyle": "round,pad=0.3"},
    )
    ax.text(
        0.66,
        0.95,
        "High VGS: on-current region",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color="#374151",
        bbox={"facecolor": "white", "alpha": 0.76, "edgecolor": "#d1d5db", "boxstyle": "round,pad=0.3"},
    )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.13, top=0.9)
    return fig


def plot_actual_vs_predicted(bundle):
    frame = bundle["frame"]
    features = bundle["features"]
    actual = np.clip(np.abs(frame[TARGET_COLUMN].to_numpy(dtype=float)), CURRENT_EPS, None)
    best_model_name = bundle["metrics"].sort_values("RMSE").iloc[0]["Model"]
    model_key = {"LR": "lr", "RF": "rf", "RF with GS": "rf_gs"}[best_model_name]
    predicted = np.clip(bundle[model_key].predict(frame[features]), CURRENT_EPS, None)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.scatter(actual, predicted, color="#2563eb", s=38, alpha=0.85)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], color="#111827", linestyle="--", linewidth=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:.0e}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:.0e}"))
    ax.set_xlabel("Actual TCAD ID (A)")
    ax.set_ylabel("ML Predicted ID (A)")
    ax.grid(True, which="major", alpha=0.22)
    ax.set_title(f"Prediction Accuracy ({best_model_name}): closer to dashed line is better", pad=14)
    ax.text(
        0.03,
        0.95,
        "Good fit region",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color="#111827",
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#d1d5db", "boxstyle": "round,pad=0.35"},
    )
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.9)
    return fig


def plot_model_metrics(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    models = metrics["Model"].tolist()

    axes[0].bar(models, metrics["R-square"], color="#2563eb")
    axes[0].set_title("R-square: higher is better")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("R-square")

    axes[1].bar(models, metrics["RMSE"], color="#16a34a")
    axes[1].set_title("RMSE: lower is better")
    axes[1].set_ylabel("RMSE (A)")
    axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:.1e}"))

    for ax in axes:
        ax.grid(True, axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=12)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.82, wspace=0.35)
    return fig


def prediction_table(bundle):
    frame = bundle["frame"].copy()
    features = bundle["features"]
    frame["Actual ID (A)"] = np.clip(np.abs(frame[TARGET_COLUMN]), CURRENT_EPS, None)
    best_model_name = bundle["metrics"].sort_values("RMSE").iloc[0]["Model"]
    model_key = {"LR": "lr", "RF": "rf", "RF with GS": "rf_gs"}[best_model_name]
    frame["Predicted ID (A)"] = np.clip(bundle[model_key].predict(frame[features]), CURRENT_EPS, None)
    frame["Error factor"] = np.maximum(
        frame["Predicted ID (A)"] / frame["Actual ID (A)"],
        frame["Actual ID (A)"] / frame["Predicted ID (A)"],
    )
    cols = [col for col in ["VGS", "VDS", "Actual ID (A)", "Predicted ID (A)", "Error factor"] if col in frame.columns]
    return frame[cols].sort_values("VGS" if "VGS" in frame.columns else cols[0])


st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1180px;}
    h1 {font-size: 2.25rem !important; line-height: 1.12 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("TCAD ML Surrogate Dashboard")
st.caption("LR, Random Forest, and Grid-Search Random Forest comparison for TCAD current prediction.")

data_files = list_data_files()
if not data_files:
    st.error("No Excel or CSV data files were found in this project folder.")
    st.stop()

with st.sidebar:
    st.header("Data")
    if st.button("Refresh folder"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    default_index = data_files.index("req_ds.xlsx") if "req_ds.xlsx" in data_files else 0
    selected_file = st.selectbox("Dataset", data_files, index=default_index)
    df = load_dataset(selected_file)

    all_features = default_features(df)
    selected_features = st.multiselect("Model features", all_features, default=all_features)
    test_size = st.slider("Test split", 0.10, 0.50, 0.25, 0.05)

    st.header("Saved Models")
    pkl_files = [file.name for file in sorted(ROOT.glob("*.pkl"))]
    selected_model_file = st.selectbox("Optional pickle model", ["Train from dataset"] + pkl_files)

if TARGET_COLUMN not in df.columns:
    st.error(f"The selected dataset must contain an `{TARGET_COLUMN}` target column.")
    st.stop()
if not selected_features:
    st.error("Select at least one numeric feature.")
    st.stop()

try:
    bundle = train_models(selected_file, tuple(selected_features), test_size)
except Exception as exc:
    st.error(str(exc))
    st.stop()

frame = bundle["frame"]
metrics = bundle["metrics"]
metrics = normalize_metric_columns(metrics)
parameters = extract_parameters(df)
quality = dataset_quality(df, selected_features)
best_row = metrics.sort_values("RMSE").iloc[0]

st.caption(f"Dataset: {selected_file}")
st.info(f"Best model: {best_row['Model']} with RMSE {best_row['RMSE']:.3e} and R-square {best_row['R-square']:.4f}.")

tab_predict, tab_compare, tab_parameters, tab_quality, tab_data, tab_files = st.tabs(
    ["Prediction", "Model Quality", "Device Parameters", "Dataset Quality", "Data Preview", "Project Files"]
)

with tab_predict:
    st.subheader("Predict Drain Current")
    st.write("Choose the device and bias values below. The app predicts drain current `ID` and then sweeps one selected input to draw the I-V curve.")
    input_values = build_input_values(frame, selected_features)
    input_row = pd.DataFrame([input_values])[selected_features]

    lr_value = float(np.clip(10 ** bundle["lr"].predict(input_row)[0], CURRENT_EPS, None))
    rf_value = float(np.clip(bundle["rf"].predict(input_row)[0], CURRENT_EPS, None))
    rf_gs_stats = prediction_uncertainty(bundle["rf_gs"], input_row)
    pred_cols = st.columns(4)
    pred_cols[0].metric("LR ID", f"{lr_value:.4e} A")
    pred_cols[1].metric("RF ID", f"{rf_value:.4e} A")
    pred_cols[2].metric("RF with GS ID", f"{rf_gs_stats['mean']:.4e} A")
    pred_cols[3].metric("GS band", f"{rf_gs_stats['lower']:.1e} to {rf_gs_stats['upper']:.1e} A")
    st.caption(f"Grid Search selected: {bundle['gs_params']}")

    if selected_model_file != "Train from dataset":
        saved_model, error = try_load_pickle_model(selected_model_file)
        if error:
            st.warning(f"Could not load `{selected_model_file}`: {error}")
        else:
            try:
                saved_pred = saved_model.predict(input_row)[0]
                st.info(f"`{selected_model_file}` prediction: {float(saved_pred):.4e} A")
            except Exception as exc:
                st.warning(f"`{selected_model_file}` loaded, but could not predict with the selected features: {exc}")

    st.subheader("I-V Sweep")
    st.caption("The y-axis is logarithmic because semiconductor current changes by several orders of magnitude from leakage to on-current.")
    sweep_default = "VGS" if "VGS" in selected_features else selected_features[0]
    sweep_feature = st.selectbox(
        "Sweep feature",
        selected_features,
        index=selected_features.index(sweep_default),
    )
    st.pyplot(plot_iv_curve(bundle, input_values, sweep_feature), width="stretch")

with tab_compare:
    st.subheader("Model Quality")
    st.info(model_explanation(metrics))
    display_metrics = metrics[["Model", "R-square", "RMSE"]].copy()
    display_metrics["R-square"] = display_metrics["R-square"].map(lambda value: f"{value:.4f}")
    display_metrics["RMSE"] = display_metrics["RMSE"].map(lambda value: f"{value:.4e}")
    st.dataframe(display_metrics, width="stretch", hide_index=True)
    st.pyplot(plot_model_metrics(metrics), width="stretch")
    st.pyplot(plot_actual_vs_predicted(bundle), width="stretch")
    st.subheader("Point-by-Point Prediction Table")
    st.dataframe(prediction_table(bundle), width="stretch", hide_index=True)
    st.caption(f"Metrics are calculated on {bundle['test_rows']} held-out rows when enough data is available.")

with tab_parameters:
    st.subheader("Extracted TCAD Device Parameters")
    if parameters.empty:
        st.warning("Parameter extraction needs at least `VGS` and `ID` columns.")
    else:
        st.dataframe(parameters, width="stretch", hide_index=True)

with tab_quality:
    st.subheader("Dataset Quality Checks")
    st.dataframe(quality, width="stretch", hide_index=True)

    warnings = []
    if quality["Missing"].sum() > 0:
        warnings.append("Missing numeric values were found.")
    if TARGET_COLUMN in df.columns and (pd.to_numeric(df[TARGET_COLUMN], errors="coerce") < 0).any():
        warnings.append("Negative drain-current values are present; the app uses absolute current for modeling.")
    zero_feature_rows = (numeric_dataset(df)[selected_features] == 0).all(axis=1).sum()
    if zero_feature_rows:
        warnings.append(f"{zero_feature_rows} rows have all selected feature values equal to zero.")

    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.success("No major quality warnings for the selected feature set.")

with tab_data:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(200), width="stretch")

with tab_files:
    st.subheader("Project Files")
    project_files = list_project_files()
    if project_files.empty:
        st.info("No supported project files were found in this folder.")
    else:
        st.dataframe(project_files, width="stretch", hide_index=True)
        st.caption("Only `.xlsx` and `.csv` files are used as model datasets. Reports, slides, PDFs, notebooks, and saved models are listed here for project tracking.")

report = make_report_bytes(parameters, metrics, quality)
st.download_button(
    "Download analysis report",
    data=report,
    file_name="tcad_ml_surrogate_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

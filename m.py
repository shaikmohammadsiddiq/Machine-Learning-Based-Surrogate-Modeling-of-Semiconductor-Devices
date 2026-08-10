"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


class TCADParameterExtractor:
    def __init__(self, excel_file):
        self.excel_file = excel_file
        self.df = pd.read_excel(excel_file)
        self.df.columns = self.df.columns.str.strip()

        self.results_df = None
        self.prediction_models = {}
        self.metrics_rows = []

        self.plot_dir = Path("tcad_plots")
        self.plot_dir.mkdir(exist_ok=True)

        self.required_cols = ['L', 'W', 'tox', 'Sub_dop', 'Src_dop', 'Drn_dop', 'Temp', 'VGS', 'VDS', 'ID']
        self._validate_input()

    def _validate_input(self):
        missing = [c for c in self.required_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def extract_device_parameters(self):
        groupby_cols = ['L', 'W', 'tox', 'Sub_dop', 'Src_dop', 'Drn_dop', 'Temp']
        results = []

        for config, group in self.df.groupby(groupby_cols, dropna=False):
            group = group.sort_values('VGS').reset_index(drop=True)

            vgs = group['VGS'].values.astype(float)
            id_data = np.abs(group['ID'].values.astype(float))
            vds = float(group['VDS'].iloc[0])

            vt = self._calculate_vt_interpolated(vgs, id_data)
            gm_max = self._calculate_gm_max(vgs, id_data)
            ss = self._calculate_ss(vgs, id_data, vt)

            ioff = abs(group.loc[group['VGS'].idxmin(), 'ID'])
            ion = abs(group.loc[group['VGS'].idxmax(), 'ID'])

            ion_ioff = ion / ioff if ioff > 1e-20 else np.inf
            wl_ratio = config[1] / config[0] if config[0] != 0 else 0

            config_key = f"L{config[0]:.2e}_W{config[1]:.2e}_T{config[6]}"

            self.prediction_models[config_key] = {
                'vgs': vgs,
                'id_data': id_data,
                'vt': vt
            }

            results.append({
                'L (m)': config[0],
                'W (m)': config[1],
                'tox (m)': config[2],
                'W/L': wl_ratio,
                'Temp (K)': config[6],
                'VDS (V)': vds,
                'Vt (V)': vt,
                'Gm_max (A/V)': gm_max,
                'SS (mV/dec)': ss,
                'Ioff (A)': ioff,
                'Ion (A)': ion,
                'Ion/Ioff': ion_ioff,
                'config_key': config_key
            })

        self.results_df = pd.DataFrame(results)
        return self.results_df

    def _calculate_vt_interpolated(self, vgs, id_data, ith=1e-8):
        idx = np.where(id_data >= ith)[0]
        if len(idx) == 0:
            return 0.0

        k = idx[0]
        if k == 0:
            return float(vgs[0])

        x1, y1 = vgs[k - 1], id_data[k - 1]
        x2, y2 = vgs[k], id_data[k]

        if y2 == y1:
            return float(x2)

        return float(x1 + (ith - y1) * (x2 - x1) / (y2 - y1))

    def _calculate_gm_max(self, vgs, id_data):
        if len(vgs) < 3:
            return 0.0
        return float(np.max(np.gradient(id_data, vgs)))

    def _calculate_ss(self, vgs, id_data, vt):
        mask = (vgs < vt) & (id_data > 1e-20)
        if np.sum(mask) < 3:
            return np.nan

        vgs_sub = vgs[mask]
        log_id = np.log10(id_data[mask])

        design = np.column_stack([log_id, np.ones_like(log_id)])
        slope = np.linalg.lstsq(design, vgs_sub, rcond=None)[0][0]
        return float(slope * 1000)

    # ===============================
    # Behavior-aware model
    # ===============================
    def build_behavior_models(self):
        print("\n[Building Behavior Models]")

        for key, data in self.prediction_models.items():
            vgs = data['vgs']
            id_data = data['id_data']
            vt = data['vt']

            X = vgs.reshape(-1, 1)

            sub_mask = vgs < vt
            strong_mask = ~sub_mask

            entry = {'vt': vt}

            # Subthreshold (log scale)
            if np.sum(sub_mask) >= 4:
                y_sub = np.log10(np.clip(id_data[sub_mask], 1e-30, None))
                m_sub = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
                m_sub.fit(X[sub_mask], y_sub)
                entry['sub_model'] = m_sub
            else:
                entry['sub_model'] = None

            # Strong inversion
            if np.sum(strong_mask) >= 4:
                y_str = id_data[strong_mask]
                m_str = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
                m_str.fit(X[strong_mask], y_str)
                entry['strong_model'] = m_str
            else:
                entry['strong_model'] = None

            self.prediction_models[key]['models'] = entry
            print(f"✓ Model trained for {key}")

    # ===============================
    # Smooth transition prediction
    # ===============================
    def predict_id(self, key, vgs_new):
        data = self.prediction_models[key]['models']
        vt = data['vt']

        vgs_new = np.atleast_1d(vgs_new)
        X = vgs_new.reshape(-1, 1)

        sub_model = data['sub_model']
        strong_model = data['strong_model']

        pred_sub = np.zeros_like(vgs_new)
        pred_str = np.zeros_like(vgs_new)

        if sub_model:
            pred_sub = 10 ** sub_model.predict(X)
        if strong_model:
            pred_str = strong_model.predict(X)

        # 🔥 Smooth blending near Vt
        delta = 0.05  # smoothing region
        alpha = np.clip((vgs_new - (vt - delta)) / (2 * delta), 0, 1)

        pred = (1 - alpha) * pred_sub + alpha * pred_str

        return np.clip(pred, 1e-30, None)

    # ===============================
    # Plot + metrics
    # ===============================
    def create_plots(self):
        print("\n[Creating Plots]")

        for key, data in self.prediction_models.items():
            vgs = data['vgs']
            id_data = data['id_data']
            vt = data['vt']

            id_fit = self.predict_id(key, vgs)

            r2 = r2_score(id_data, id_fit)
            rmse = np.sqrt(mean_squared_error(id_data, id_fit))

            print(f"\n📊 {key} → R²={r2:.5f}, RMSE={rmse:.2e}")

            vgs_new = np.linspace(vgs.min(), vgs.max(), 200)
            id_pred = self.predict_id(key, vgs_new)

            gm = np.gradient(id_pred, vgs_new)

            fig, ax = plt.subplots(1, 3, figsize=(16, 4))

            ax[0].plot(vgs, id_data, 'o')
            ax[0].plot(vgs_new, id_pred, '--')
            ax[0].axvline(vt, color='r')
            ax[0].set_title("ID-VGS")

            ax[1].semilogy(vgs, id_data, 'o')
            ax[1].semilogy(vgs_new, id_pred, '--')
            ax[1].set_title("Log ID")

            ax[2].plot(vgs_new, gm)
            ax[2].set_title("gm")

            fig.suptitle(f"{key} | R²={r2:.4f}")
            fig.savefig(self.plot_dir / f"{key}.png")
            plt.close()

    def run(self):
        self.extract_device_parameters()
        self.build_behavior_models()
        self.create_plots()


if __name__ == "__main__":
    obj = TCADParameterExtractor("req_ds.xlsx")
    obj.run()
    """
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt


class TCADModel:
    def __init__(self, file):
        self.df = pd.read_excel(file)
        self.df.columns = self.df.columns.str.strip()

        self.prediction_models = {}
        self.results_df = None
        self.metrics_rows = []

        self.plot_dir = Path("tcad_plots")
        self.plot_dir.mkdir(exist_ok=True)

        self.required_cols = ['L', 'W', 'tox', 'Sub_dop', 'Src_dop', 'Drn_dop', 'Temp', 'VGS', 'ID']
        self._validate_input()

    # -----------------------------
    def _validate_input(self):
        missing = [c for c in self.required_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # -----------------------------
    def extract_device_parameters(self):
        group_cols = ['L', 'W', 'tox', 'Sub_dop', 'Src_dop', 'Drn_dop', 'Temp']
        results = []

        for config, group in self.df.groupby(group_cols, dropna=False):
            group = group.sort_values('VGS')

            vgs = group['VGS'].values.astype(float)
            id_data = np.abs(group['ID'].values.astype(float))

            vt = self._calculate_vt(vgs, id_data)

            key = f"L{config[0]:.2e}_W{config[1]:.2e}_T{config[6]}"

            self.prediction_models[key] = {
                "vgs": vgs,
                "id_data": id_data,
                "vt": vt
            }

            results.append({
                "Config": key,
                "Vt (V)": vt
            })

        self.results_df = pd.DataFrame(results)

    # -----------------------------
    def _calculate_vt(self, vgs, id_data, ith=1e-8):
        idx = np.where(id_data >= ith)[0]
        if len(idx) == 0:
            return 0.0

        k = idx[0]
        if k == 0:
            return float(vgs[0])

        x1, y1 = vgs[k - 1], id_data[k - 1]
        x2, y2 = vgs[k], id_data[k]

        if y2 == y1:
            return float(x2)

        return float(x1 + (ith - y1) * (x2 - x1) / (y2 - y1))

    # -----------------------------
    def build_behavior_models(self):
        print("\n[Building Behavior Models]")

        for key, data in self.prediction_models.items():
            vgs = data['vgs']
            id_data = data['id_data']
            vt = data['vt']

            X = vgs.reshape(-1, 1)

            sub_mask = vgs < vt
            strong_mask = ~sub_mask

            model_data = {"vt": vt, "sub": None, "strong": None}

            # Subthreshold
            if np.sum(sub_mask) >= 4:
                y_sub = np.log10(np.clip(id_data[sub_mask], 1e-30, None))
                sub_model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
                sub_model.fit(X[sub_mask], y_sub)
                model_data["sub"] = sub_model

            # Strong inversion
            if np.sum(strong_mask) >= 4:
                strong_model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
                strong_model.fit(X[strong_mask], id_data[strong_mask])
                model_data["strong"] = strong_model

            self.prediction_models[key]["model"] = model_data
            print(f"✓ Model trained for {key}")

    # -----------------------------
    def predict_id(self, key, vgs_new):
        model = self.prediction_models[key]["model"]
        vt = model["vt"]

        vgs_new = np.atleast_1d(vgs_new).astype(float)
        X = vgs_new.reshape(-1, 1)

        sub_pred = np.zeros_like(vgs_new)
        str_pred = np.zeros_like(vgs_new)

        if model["sub"] is not None:
            sub_pred = 10 ** model["sub"].predict(X)

        if model["strong"] is not None:
            str_pred = model["strong"].predict(X)

        if model["sub"] is None:
            return np.clip(str_pred, 1e-30, None)

        if model["strong"] is None:
            return np.clip(sub_pred, 1e-30, None)

        # Smooth transition
        delta = 0.05
        alpha = np.clip((vgs_new - (vt - delta)) / (2 * delta), 0, 1)

        pred = (1 - alpha) * sub_pred + alpha * str_pred
        return np.clip(pred, 1e-30, None)

    # -----------------------------
    def evaluate_model(self):
        print("\n[Model Evaluation]")

        for key, data in self.prediction_models.items():
            vgs = data['vgs']
            id_actual = data['id_data']
            vt = data['vt']

            id_pred = self.predict_id(key, vgs)

            r2 = r2_score(id_actual, id_pred)
            rmse = np.sqrt(mean_squared_error(id_actual, id_pred))

            self.metrics_rows.append({
                "Config": key,
                "Vt": vt,
                "R2": r2,
                "RMSE": rmse
            })

            print("\n==============================")
            print(f"Device: {key}")
            print(f"R² Score : {r2:.5f}")
            print(f"RMSE     : {rmse:.6e}")
            print("==============================")

            # ✅ CLEAN PLOT (NO EXTRA INFO)
            vgs_new = np.linspace(vgs.min(), vgs.max(), 200)
            id_curve = self.predict_id(key, vgs_new)

            plt.figure(figsize=(6, 4))
            plt.plot(vgs, id_actual, 'o', label='Actual')
            plt.plot(vgs_new, id_curve, '--', label='Predicted')

            plt.xlabel("VGS (V)")
            plt.ylabel("ID (A)")
            plt.title("ID–VGS Characteristics")
            plt.legend()
            plt.grid()

            file = self.plot_dir / f"{key}.png"
            plt.savefig(file)
            plt.close()

            print(f"📊 Plot saved: {file}")

    # -----------------------------
    def save_results(self, file="final_output.xlsx"):
        with pd.ExcelWriter(file, engine="openpyxl") as writer:
            self.df.to_excel(writer, sheet_name="RawData", index=False)
            self.results_df.to_excel(writer, sheet_name="Parameters", index=False)
            pd.DataFrame(self.metrics_rows).to_excel(writer, sheet_name="Metrics", index=False)

        print(f"\n✅ Results saved to {file}")

    # -----------------------------
    def run(self):
        self.extract_device_parameters()
        self.build_behavior_models()
        self.evaluate_model()
        self.save_results()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    model = TCADModel("req_ds.xlsx")
    model.run()

    print("\n🔥 DONE: Clean model + clean plot ready!")

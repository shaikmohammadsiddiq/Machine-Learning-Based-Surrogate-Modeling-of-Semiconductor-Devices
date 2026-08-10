"""
Random Forest Test with Zero-Only Excel Data
Works even if Excel has no column names


import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

def test_random_forest_with_zeros():

    print("="*60)
    print("RANDOM FOREST MODEL - ZERO ERROR TEST")
    print("="*60)

    # Step 1: Load Excel file
    print("\n[1] Loading Excel file...")
    try:
        data = pd.read_excel('test_zeros.xlsx')
        print("✅ Excel file loaded successfully")
        print(f"   Shape: {data.shape}")
    except Exception as e:
        print(f"❌ Error loading Excel: {e}")
        return

    # Step 2: Convert everything to numeric (safety)
    data = data.apply(pd.to_numeric, errors='coerce').fillna(0)

    # Step 3: Automatically separate features and target
    print("\n[2] Separating features and target automatically...")

    if data.shape[1] < 2:
        print("❌ Need at least 2 columns (features + target)")
        return

    X = data.iloc[:, :-1].values   # All columns except last
    y = data.iloc[:, -1].values    # Last column as target

    print(f"   Features shape: {X.shape}")
    print(f"   Target shape: {y.shape}")

    # Step 4: Check zero data
    print("\n[3] Checking zero values...")
    zero_count = np.sum(X == 0)
    total_values = X.size
    print(f"   Zero values: {zero_count}/{total_values}")

    # Step 5: Create Random Forest (NO scaling needed)
    print("\n[4] Creating Random Forest model...")
    model = RandomForestRegressor(
        n_estimators=10,
        max_depth=5,
        random_state=42
    )
    print("✅ Model created")

    # Step 6: Train model
    print("\n[5] Training model...")
    try:
        model.fit(X, y)
        print("✅ Model trained successfully")
    except Exception as e:
        print(f"❌ Training error: {e}")
        return

    # Step 7: Predict
    print("\n[6] Making predictions...")
    predictions = model.predict(X)

    print("Predictions:")
    print(predictions)

    # Step 8: Error checks
    print("\n[7] Checking for numerical errors...")

    if np.isnan(predictions).any():
        print("❌ NaN detected")
    else:
        print("✅ No NaN")

    if np.isinf(predictions).any():
        print("❌ Infinity detected")
    else:
        print("✅ No Infinity")

    print("\n" + "="*60)
    print("FINAL RESULT")
    print("="*60)
    print("✅ Model successfully handled zero-only Excel data!")
    print("🎉 Pipeline is stable and error-free.")
    print("Number of trees:", len(model.estimators_))


if __name__ == "__main__":
    test_random_forest_with_zeros()
"""

import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.drawing.image import Image as XLImage
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from sklearn.ensemble import RandomForestRegressor
import os


class TCADParameterExtractor:
    def __init__(self, excel_file):
        self.excel_file = excel_file
        self.df = pd.read_excel(excel_file)

        # ✅ Fix column spacing issues
        self.df.columns = self.df.columns.str.strip()

        self.results_df = None
        self.prediction_models = {}
        self.plot_dir = "tcad_plots"

        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir)

    def extract_device_parameters(self):

        # ✅ MATCHES YOUR EXCEL
        groupby_cols = ['L', 'W', 'tox', 'Sub_dop', 'Src_dop', 'Drn_dop', 'Temp']

        results = []

        for config, group in self.df.groupby(groupby_cols, dropna=False):

            group = group.sort_values('VGS').reset_index(drop=True)

            vgs = group['VGS'].values
            id_data = np.abs(group['ID'].values)
            vds = group['VDS'].iloc[0]

            vt = self._calculate_vt(vgs, id_data)
            gm = self._calculate_gm(vgs, id_data, vt)
            ss = self._calculate_ss(vgs, id_data, vt)

            ioff = id_data[0]
            ion = id_data[-1]

            ion_ioff = ion / ioff if ioff > 1e-20 else np.inf
            wl_ratio = config[1] / config[0] if config[0] != 0 else 0

            config_key = f"L{config[0]:.2e}_W{config[1]:.2e}_T{config[6]}"

            self.prediction_models[config_key] = {
                'vgs': vgs,
                'id_data': id_data,
                'config': config,
                'vds': vds
            }

            result = {
                'VGS': group['VGS'].iloc[-1],
                'VDS': vds,
                'L (m)': config[0],
                'W (m)': config[1],
                'tox (m)': config[2],
                'W/L': wl_ratio,
                'Sub_dop (cm⁻³)': config[3],
                'Src_dop (cm⁻³)': config[4],
                'Drn_dop (cm⁻³)': config[5],
                'Temp (K)': config[6],
                'Vt (V)': vt,
                'Gm (A/V)': gm,
                'SS (mV/dec)': ss,
                'Ioff (A)': ioff,
                'Ion (A)': ion,
                'Ion/Ioff': ion_ioff,
                'config_key': config_key
            }

            results.append(result)

        self.results_df = pd.DataFrame(results)
        return self.results_df

    def _calculate_vt(self, vgs, id_data):
        threshold_current = 1e-8
        idx = np.where(id_data > threshold_current)[0]

        if len(idx) > 0:
            return float(vgs[idx[0]])

        return 0.0

    def _calculate_gm(self, vgs, id_data, vt):
        above_vt = vgs > vt

        if np.sum(above_vt) > 2:
            vgs_above = vgs[above_vt][:5]
            id_above = id_data[above_vt][:5]

            if len(vgs_above) > 1:
                dv = vgs_above[-1] - vgs_above[0]
                return float((id_above[-1] - id_above[0]) / dv) if dv != 0 else 0.0

        return 0.0

    def _calculate_ss(self, vgs, id_data, vt):
        subvt_mask = (vgs < vt) & (id_data > 1e-20)

        if np.sum(subvt_mask) > 2:
            vgs_sub = vgs[subvt_mask]
            id_sub = id_data[subvt_mask]

            log_id = np.log10(id_sub)

            if np.max(log_id) - np.min(log_id) > 0.1:
                design = np.column_stack([log_id, np.ones_like(log_id)])
                slope = np.linalg.lstsq(design, vgs_sub, rcond=None)[0][0]
                return float(slope * 1000)

        return 100.0

    def build_prediction_model(self):
        print("\n[Building Prediction Models]")

        for key, data in self.prediction_models.items():

            vgs = data['vgs'].reshape(-1, 1)
            id_data = data['id_data']

            model = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42)
            model.fit(vgs, np.log10(id_data + 1e-20))

            self.prediction_models[key]['model'] = model

            print(f"✓ Model trained for {key}")

    def predict_id(self, config_key, vgs_new):

        data = self.prediction_models[config_key]
        model = data['model']

        vgs_new = np.atleast_1d(vgs_new).reshape(-1, 1)

        log_id = model.predict(vgs_new)
        return 10 ** log_id

    def create_vi_plots(self):

        print("\n[Creating VI Plots]")
        plot_files = {}

        for key, data in self.prediction_models.items():

            vgs = data['vgs']
            id_data = data['id_data']

            vgs_new = np.linspace(vgs.min(), vgs.max(), 100)
            id_pred = self.predict_id(key, vgs_new)

            plt.figure()

            plt.plot(vgs, id_data, 'o', label="Actual")
            plt.plot(vgs_new, id_pred, '--', label="Predicted")

            plt.xlabel("VGS")
            plt.ylabel("ID")
            plt.title(f"VI Curve ({key})")
            plt.legend()
            plt.grid()

            file = os.path.join(self.plot_dir, f"{key}.png")
            plt.savefig(file)
            plt.close()

            plot_files[key] = file
            print(f"✓ Saved: {file}")

        return plot_files

    def add_to_excel(self):

        self.build_prediction_model()
        plots = self.create_vi_plots()

        wb = load_workbook(self.excel_file)
        ws = wb.active

        max_col = ws.max_column

        headers = ['Vt', 'Gm', 'SS', 'Ion', 'Ioff', 'Ion/Ioff']

        for i, h in enumerate(headers, start=max_col + 1):
            ws.cell(row=1, column=i, value=h)

        for i, (_, row) in enumerate(self.results_df.iterrows(), start=2):
            ws.cell(row=i, column=max_col + 1, value=row['Vt (V)'])
            ws.cell(row=i, column=max_col + 2, value=row['Gm (A/V)'])
            ws.cell(row=i, column=max_col + 3, value=row['SS (mV/dec)'])
            ws.cell(row=i, column=max_col + 4, value=row['Ion (A)'])
            ws.cell(row=i, column=max_col + 5, value=row['Ioff (A)'])
            ws.cell(row=i, column=max_col + 6, value=row['Ion/Ioff'])

        wb.save("final_output.xlsx")
        print("\n✅ Excel saved as final_output.xlsx")


def main():
    file = "req_ds.xlsx"

    obj = TCADParameterExtractor(file)
    obj.extract_device_parameters()
    obj.add_to_excel()

    print("\n🔥 DONE: VI plots + prediction ready!")


if __name__ == "__main__":
    main()

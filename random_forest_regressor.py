
"""
Simple Random Forest Model Test with Zero Excel Data
Tests for errors when all inputs are zeros


import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def test_random_forest_with_zeros():
    #Test Random Forest model with zero-only Excel data

    print("=" * 60)
    print("RANDOM FOREST MODEL - ZERO ERROR TEST")
    print("=" * 60)

    # Step 1: Load Excel file
    print("\n[1] Loading Excel file...")
    try:
        data = pd.read_excel('req_with_zeroes.xlsx')   # ✅ UPDATED FILE NAME
        print("✅ Excel file loaded successfully")
        print(f"Shape: {data.shape}")
        print("\nData Preview:")
        print(data)
    except FileNotFoundError:
        print("❌ ERROR: req_with_zeroes.xlsx not found!")
        return False
    except Exception as e:
        print(f"❌ ERROR loading Excel: {e}")
        return False

    # Step 2: Separate features and target
    print("\n[2] Separating features and target...")
    try:
        X = data[['VGS', 'VDS', 'L', 'tox', 'Nd_Na']].values
        y = data['ID'].values
        print(f"✅ Features shape: {X.shape}")
        print(f"✅ Target shape: {y.shape}")
    except KeyError as e:
        print(f"❌ ERROR: Missing column {e}")
        return False

    # Step 3: Check zero values
    print("\n[3] Checking zero values...")
    zero_count = np.sum(X == 0)
    total_values = X.size
    print(f"Zero values: {zero_count}/{total_values}")

    if zero_count == total_values:
        print("⚠️  All feature values are zero (intended test case)")

    # Step 4: Replace zeros with small epsilon (for safety in math ops)
    print("\n[4] Handling zero values...")
    epsilon = 1e-12
    X_safe = np.where(X == 0, epsilon, X)
    print(f"✅ Replaced zeros with {epsilon}")

    # Step 5: Normalize (Optional but included)
    print("\n[5] Normalizing data...")
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_safe)
        print("✅ Normalization successful")
    except Exception as e:
        print(f"❌ ERROR during normalization: {e}")
        return False

    # Step 6: Create Random Forest model
    print("\n[6] Creating Random Forest model...")
    model = RandomForestRegressor(
        n_estimators=10,
        max_depth=5,
        random_state=42
    )
    print("✅ Model created")

    # Step 7: Train model
    print("\n[7] Training model...")
    try:
        model.fit(X_scaled, y)
        print("✅ Model trained successfully (NO ERRORS)")
    except Exception as e:
        print(f"❌ ERROR during training: {e}")
        return False

    # Step 8: Predict
    print("\n[8] Making predictions...")
    try:
        predictions = model.predict(X_scaled)
        print("✅ Predictions generated")
        print("Predictions:", predictions)
    except Exception as e:
        print(f"❌ ERROR during prediction: {e}")
        return False

    # Step 9: Check for errors
    print("\n[9] Checking for NaN / Inf / Negative values...")

    errors_found = []

    if np.isnan(predictions).any():
        errors_found.append("NaN values found")
    else:
        print("✅ No NaN values")

    if np.isinf(predictions).any():
        errors_found.append("Infinite values found")
    else:
        print("✅ No Infinite values")

    if (predictions < 0).any():
        errors_found.append("Negative predictions found")
    else:
        print("✅ No negative predictions")

    print("\n" + "=" * 60)
    print("TEST RESULT")
    print("=" * 60)

    if len(errors_found) == 0:
        print("✅✅✅ ALL TESTS PASSED - NO ERRORS FOUND ✅✅✅")
        print("Random Forest successfully handled zero Excel data!")
        return True
    else:
        print(f"❌ Found {len(errors_found)} error(s):")
        for err in errors_found:
            print("-", err)
        return False


if __name__ == "__main__":
    success = test_random_forest_with_zeros()

    if success:
        print("\n🎉 Model is ready for real data!")
    else:
        print("\n⚠️ Fix errors before using real data!")
"""
import pandas as pd
import numpy as np
from openpyxl import load_workbook
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os


class TCADModel:
    def __init__(self, file):
        self.file = file
        self.df = pd.read_excel(file)

        # Clean column names
        self.df.columns = self.df.columns.str.strip()

        self.models = {}
        self.plot_dir = "tcad_plots"

        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir)

    def build_models(self):

        group_cols = ['L', 'W', 'tox', 'Sub_dop', 'Src_dop', 'Drn_dop', 'Temp']

        for config, group in self.df.groupby(group_cols):

            group = group.sort_values('VGS')

            vgs = group['VGS'].values
            id_data = np.clip(group['ID'].values, 1e-12, None)

            key = f"L{config[0]:.2e}_W{config[1]:.2e}_T{config[6]}"

            # ✅ Cubic interpolation (BEST)
            model = interp1d(vgs, id_data, kind='cubic', fill_value="extrapolate")

            self.models[key] = {
                "model": model,
                "vgs": vgs,
                "id": id_data
            }

            print(f"✓ Model created for {key}")

    def plot_curves(self):

        print("\n[Generating VI Plots]")

        for key, data in self.models.items():

            vgs = data["vgs"]
            id_actual = data["id"]

            vgs_new = np.linspace(vgs.min(), vgs.max(), 200)
            id_pred = data["model"](vgs_new)

            plt.figure(figsize=(7,5))

            # Actual points
            plt.plot(vgs, id_actual, 'o', label="Actual")

            # Smooth predicted curve
            plt.plot(vgs_new, id_pred, '-', label="Interpolated")

            plt.xlabel("VGS (V)")
            plt.ylabel("ID (A)")
            plt.title(f"VI Curve ({key})")

            plt.grid(True)
            plt.legend()

            file = os.path.join(self.plot_dir, f"{key}.png")
            plt.savefig(file)
            plt.show()

            print(f"✓ Plot saved: {file}")

    def run(self):
        self.build_models()
        self.plot_curves()


# ======================
# MAIN
# ======================

if __name__ == "__main__":
    model = TCADModel("req_ds.xlsx")
    model.run()
"""
Comparison: Random Forest vs Division/Log Instability
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')


def run_comparison():

    print("="*60)
    print("MODEL STABILITY COMPARISON")
    print("="*60)

    # Load Excel file
    try:
        data = pd.read_excel('test_zeros.xlsx')
    except Exception as e:
        print("Error loading Excel:", e)
        return

    # Convert to numeric
    data = data.apply(pd.to_numeric, errors='coerce').fillna(0)

    # Separate features and target
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    print("\n[1] Random Forest Training")
    model = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
    model.fit(X, y)     
    predictions = model.predict(X)

    print("Predictions:", predictions)

    if np.isnan(predictions).any() or np.isinf(predictions).any():
        print("Random Forest produced numerical error ❌")
    else:
        print("Random Forest is numerically stable ✅")

    # --------------------------------------------------
    print("\n[2] Manual Division by Zero Example")

    try:
        division_test = 1 / X
        print("Division Result:", division_test)
    except Exception as e:
        print("Division Error:", e)

    # --------------------------------------------------
    print("\n[3] Logarithm of Zero Example")

    log_test = np.log(X)
    print("Log Result:", log_test)

    if np.isinf(log_test).any():
        print("Log produced infinity ❌")

    # --------------------------------------------------
    print("\n[4] Normalization (Standardization) Example")

    mean = np.mean(X)
    std = np.std(X)

    print("Standard Deviation:", std)

    try:
        normalized = (X - mean) / std
        print("Normalized Result:", normalized)
    except Exception as e:
        print("Normalization Error:", e)

    if std == 0:
        print("Normalization failed due to division by zero ❌")

    print("\n" + "="*60)
    print("FINAL CONCLUSION")
    print("="*60)
    print("Random Forest works because it uses comparison and averaging.")
    print("Division and log operations fail with zero values.")


if __name__ == "__main__":
    run_comparison()

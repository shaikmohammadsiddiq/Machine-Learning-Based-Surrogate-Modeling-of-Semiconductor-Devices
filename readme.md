# TCAD ML Surrogate Dashboard

Machine-learning surrogate modeling for semiconductor TCAD data. The project compares Linear Regression, Random Forest, and Grid-Search-tuned Random Forest models for predicting drain current (`ID`) from device and bias parameters.

## Project Highlights

- Interactive Streamlit dashboard
- TCAD dataset loading from Excel or CSV
- Column normalization for TCAD CSV exports
- LR vs RF vs RF with Grid Search comparison
- R-square and RMSE model-quality metrics
- I-D / I-V sweep visualization
- TCAD parameter extraction:
  - Threshold voltage (`Vt`)
  - Transconductance (`Gm`)
  - Subthreshold swing (`SS`)
  - `Ion`, `Ioff`, and `Ion/Ioff`
- Downloadable Excel analysis report

## Main Files

```text
app.py                         Streamlit dashboard
m.py                           TCAD parameter extraction and RF behavior model
random_forest_regressor.py     Random Forest interpolation workflow
random_forest_model_zeroes.py  Zero-value stability and TCAD report helper
rfr.ipynb                      Project notebook
requirements.txt               Python dependencies
req_ds.xlsx                    Main sample TCAD dataset
TCAD sample File 1.csv         Sample raw TCAD CSV export
tcad_plots/                    Generated TCAD plots
```

## Dataset Columns

The main model expects an `ID` target column and numeric input features such as:

```text
VGS, VDS, L, W, tox, Sub_dop, Src_dop, Drn_dop, Temp, Nd_Na
```

For raw TCAD CSV files, the app maps common names automatically:

```text
Gate Voltage  -> VGS
Drain Voltage -> VDS
Drain Current -> ID
```

## Setup

Create or activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run The Dashboard

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Model Comparison

The dashboard compares:

- `LR`: Linear Regression baseline
- `RF`: standard Random Forest Regressor
- `RF with GS`: Random Forest tuned with Grid Search

Metrics shown:

- `R-square`: higher is better
- `RMSE`: lower is better

## Notes

This project is intended as an ML surrogate modeling workflow for TCAD-generated semiconductor device data. It reduces repeated simulation effort by learning device current behavior from existing TCAD samples.

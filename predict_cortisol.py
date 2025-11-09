import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from lightgbm import LGBMRegressor
import warnings

warnings.filterwarnings("ignore")

# ---- Load CSV ----
df = pd.read_csv("synthetic_female_hormones.csv")

# ---- Encode categorical ----
df = pd.get_dummies(df, columns=['Phase', 'Label'], drop_first=True)

# ---- Feature engineering ----
df['E2_P4_ratio'] = df['Estradiol_pg/mL'] / (df['Progesterone_ng/mL'] + 1e-5)
df['LH_FSH_ratio'] = df['LH_mIU/mL'] / (df['FSH_mIU/mL'] + 1e-5)
df['Age_BMI'] = df['Age'] * df['BMI']

# ---- Prepare features and target ----
X = df.drop(columns=['Cortisol_ug/dL', 'Patient_ID'])
y = df['Cortisol_ug/dL']
y_log = np.log1p(y)  # optional log-transform

# ---- Scale features ----
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# ---- Phase-wise training ----
phase_cols = [c for c in X_scaled.columns if 'Phase_' in c]
phase_r2_results = []
y_pred_total = pd.Series(index=y.index, dtype=float)

for phase_col in phase_cols:
    idx = X_scaled[X_scaled[phase_col] == 1].index
    X_phase = X_scaled.loc[idx].drop(columns=phase_cols)
    y_phase = y_log.loc[idx]

    X_train, X_test, y_train, y_test = train_test_split(X_phase, y_phase, test_size=0.2, random_state=42)

    model = LGBMRegressor(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=20,
        num_leaves=90,
        min_child_samples=5,
        subsample=0.9,
        colsample_bytree=0.8,
        boosting_type='dart',
        random_state=42,
        verbose=0
    )
    model.fit(X_train, y_train)

    # Predict
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_test_orig = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred))
    r2 = r2_score(y_test_orig, y_pred)
    cv_r2 = cross_val_score(model, X_phase, y_phase, cv=5, scoring='r2').mean()

    phase_r2_results.append((phase_col, rmse, r2, cv_r2))
    y_pred_total.loc[idx] = np.expm1(model.predict(X_phase))

# ---- Print results ----
print("Phase-wise Cortisol Results:")
for phase, rmse, r2, cv_r2 in phase_r2_results:
    print(f"{phase}: RMSE={rmse:.3f}, R²={r2:.3f}, Mean CV R²={cv_r2:.3f}")

overall_r2 = r2_score(y, y_pred_total)
print(f"\nOverall R² (all phases combined): {overall_r2:.3f}")

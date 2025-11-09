import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load data
df = pd.read_csv('synthetic_female_hormones.csv')

# Encode categorical columns
df = pd.get_dummies(df, columns=['Phase', 'Label'], drop_first=True)

# BMI categories
df['bmi_cat'] = pd.cut(df['BMI'], bins=[0, 18.5, 24.9, 29.9, 100],
                       labels=['underweight', 'normal', 'overweight', 'obese'])
df = pd.get_dummies(df, columns=['bmi_cat'], drop_first=True)

# ---- EXTRA feature engineering ----
# Hormone ratios
df['E2_P4_ratio'] = df['Estradiol_pg/mL'] / (df['Progesterone_ng/mL'] + 1e-5)
df['LH_FSH_ratio'] = df['LH_mIU/mL'] / (df['FSH_mIU/mL'] + 1e-5)

# Encode Day as cyclical (cycle nature)
df['Day_sin'] = np.sin(2 * np.pi * df['Day'] / 28)
df['Day_cos'] = np.cos(2 * np.pi * df['Day'] / 28)

# Prepare features and target
X = df.drop(columns=['FSH_mIU/mL'])
y = df['FSH_mIU/mL']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models and hyperparams to tune
models = {
    'RandomForest': {
        'model': RandomForestRegressor(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 10],
            'min_samples_split': [2, 5, 10]
        }
    },
    'GradientBoosting': {
        'model': GradientBoostingRegressor(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 10]
        }
    },
    'XGBoost': {
        'model': XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1),
        'params': {
            'n_estimators': [100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
    }
}

best_models = {}

for name, m in models.items():
    print(f'\nTraining {name}...')
    clf = GridSearchCV(m['model'], m['params'], cv=5, scoring='r2', n_jobs=-1, error_score='raise')
    clf.fit(X_train, y_train)
    best_models[name] = clf.best_estimator_

    # Predict and eval
    y_pred = clf.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)
    cv_scores = cross_val_score(clf.best_estimator_, X, y, cv=5, scoring='r2')

    print(f'Best params: {clf.best_params_}')
    print(f'RMSE: {rmse:.3f}')
    print(f'R²: {r2:.3f}')
    print(f'CV R² scores: {cv_scores}')
    print(f'Mean CV R²: {cv_scores.mean():.3f}')

print('\nDone!')

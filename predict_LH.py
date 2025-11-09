import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load data
df = pd.read_csv('synthetic_female_hormones.csv')

# Encode categorical columns
df = pd.get_dummies(df, columns=['Phase', 'Label'], drop_first=True)

# Feature engineering
df['bmi_cat'] = pd.cut(df['BMI'], bins=[0, 18.5, 24.9, 29.9, 100],
                       labels=['underweight', 'normal', 'overweight', 'obese'])
df = pd.get_dummies(df, columns=['bmi_cat'], drop_first=True)

# Hormone ratios / interactions
df['E2_P4_ratio'] = df['Estradiol_pg/mL'] / (df['Progesterone_ng/mL'] + 1e-5)
df['LH_FSH_ratio'] = df['LH_mIU/mL'] / (df['FSH_mIU/mL'] + 1e-5)

# Encode Day as cyclical feature
df['Day_sin'] = np.sin(2 * np.pi * df['Day'] / 28)
df['Day_cos'] = np.cos(2 * np.pi * df['Day'] / 28)

# Features and target
X = df.drop(columns=['LH_mIU/mL'])
y = df['LH_mIU/mL']

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Define models and hyperparameters
models = {
    'RandomForest': {
        'model': RandomForestRegressor(random_state=42),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5]
        }
    },
    'GradientBoosting': {
        'model': GradientBoostingRegressor(random_state=42),
        'params': {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5, 7]
        }
    },
    'XGBoost': {
        'model': XGBRegressor(random_state=42, eval_metric='rmse'),
        'params': {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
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

    # Predict and evaluate
    y_pred = clf.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)
    cv_scores = cross_val_score(clf.best_estimator_, X_scaled, y, cv=5, scoring='r2')

    print(f'Best params: {clf.best_params_}')
    print(f'RMSE: {rmse:.3f}')
    print(f'R²: {r2:.3f}')
    print(f'Mean CV R²: {cv_scores.mean():.3f}')

print('\n✅ Done training LH prediction models!')

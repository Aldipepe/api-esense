import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# 1. Load data
df = pd.read_csv(r'D:\My Documents\Pictures\data_konversi_numerik_FE3Numberik.csv')
df = df.dropna()

# 2. Time series features: lag, rolling mean, differencing
target_cols = ['RED', 'GREEN', 'BLUE']
feature_cols = [
    'Temperature','Humidity','CH4','CO2','H2S','NH3','pH',
    'Temp_x_Humidity','CO2_x_CH4','NH3_x_H2S','CO2_per_CH4','NH3_per_H2S',
    'log_CO2','log_CH4','log_H2S','log_NH3','Temperature2','Humidity2'
]

n_lag = 12
for lag in range(1, n_lag+1):
    for col in feature_cols + target_cols:
        df[f'{col}_lag{lag}'] = df[col].shift(lag)

for col in feature_cols + target_cols:
    df[f'{col}_roll3'] = df[col].rolling(window=3).mean()
    df[f'{col}_roll7'] = df[col].rolling(window=7).mean()
    df[f'{col}_diff1'] = df[col].diff(1)

df = df.dropna().reset_index(drop=True)

lag_feature_cols = []
for lag in range(1, n_lag+1):
    lag_feature_cols += [f'{col}_lag{lag}' for col in feature_cols + target_cols]
roll_feature_cols = [f'{col}_roll3' for col in feature_cols + target_cols] + [f'{col}_roll7' for col in feature_cols + target_cols]
diff_feature_cols = [f'{col}_diff1' for col in feature_cols + target_cols]

final_feature_cols = feature_cols + lag_feature_cols + roll_feature_cols + diff_feature_cols

X = df[final_feature_cols]
Y = df[target_cols]

# 3. Split data (time order)
test_size = 0.2
test_len = int(len(df) * test_size)
X_train, X_test = X.iloc[:-test_len], X.iloc[-test_len:]
Y_train, Y_test = Y.iloc[:-test_len], Y.iloc[-test_len:]

# 4. Scaling
scaler_X = StandardScaler()
scaler_Y = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
Y_train_scaled = scaler_Y.fit_transform(Y_train)
Y_test_scaled = scaler_Y.transform(Y_test)

# 5. Hyperparameter grid for SVR (for MultiOutputRegressor, use base_estimator params)
tscv = TimeSeriesSplit(n_splits=5)
param_grid_svr = {
    'estimator__C': [0.1, 1, 10],
    'estimator__gamma': ['scale', 'auto'],
    'estimator__kernel': ['rbf', 'linear']
}

# 6. GridSearchCV with MultiOutputRegressor
base_svr = SVR()
multi_svr = MultiOutputRegressor(base_svr)
grid_search = GridSearchCV(
    multi_svr,
    param_grid_svr,
    cv=tscv,
    scoring='r2',
    n_jobs=-1
)
grid_search.fit(X_train_scaled, Y_train_scaled)
best_model = grid_search.best_estimator_
print(f"Best params for MultiOutput SVR: {grid_search.best_params_}")

# 7. Predict and inverse transform
Y_pred_scaled = best_model.predict(X_test_scaled)
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)

# 8. Evaluation & Residual Plot
hasil_eval = []
output_folder = r'D:\My Documents\Pictures'
os.makedirs(output_folder, exist_ok=True)
predictions_all = {}

for i, kolom in enumerate(target_cols):
    y_true = Y_test[kolom].values
    y_pred = Y_pred[:, i]
    predictions_all[kolom] = y_pred
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    hasil_eval.append({
        'Model': 'MultiOutput SVR',
        'Target': kolom,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    })
    print(f"\nMultiOutput SVR - Target: {kolom}")
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R^2  : {r2:.4f}")
    print(f"MAPE : {mape:.2f}%")

    # Plot prediction vs actual for each target
    plt.figure(figsize=(10, 5))
    plt.plot(Y_test.index, y_true, label='Actual', marker='o', linestyle='-', color='blue')
    plt.plot(Y_test.index, y_pred, label='Prediction', marker='x', linestyle='--', color='red')
    plt.title(f'MultiOutput SVR - Prediction vs Actual for {kolom} (Time Series)')
    plt.xlabel('Data Index (Time)')
    plt.ylabel(kolom)
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(output_folder, f'plot_timeseries_MultiSVR_{kolom}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved at: {plot_path}")

    # Residual plot
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 5))
    plt.plot(Y_test.index, residuals, marker='.', linestyle='-', color='purple')
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.title(f'Residual Plot for {kolom} (MultiOutput SVR)')
    plt.xlabel('Data Index (Time)')
    plt.ylabel('Residual (Actual - Prediction)')
    plt.tight_layout()
    residual_plot_path = os.path.join(output_folder, f'residual_plot_MultiSVR_{kolom}.png')
    plt.savefig(residual_plot_path)
    plt.close()
    print(f"Residual plot saved at: {residual_plot_path}")

# 9. Save evaluation results
output_path = os.path.join(output_folder, 'hasil_evaluasi_regresi_timeseries_MultiSVR.csv')
eval_df = pd.DataFrame(hasil_eval)
eval_df.to_csv(output_path, index=False)
print(f"\nEvaluation results saved to '{output_path}'")

# 10. Plot comparison for all targets
plt.figure(figsize=(12, 6))
for kolom in target_cols:
    plt.plot(Y_test.index, Y_test[kolom], label=f'Actual {kolom}', linewidth=2)
    plt.plot(Y_test.index, predictions_all[kolom], label=f'Prediction MultiSVR {kolom}', linestyle='--')
plt.title('Comparison of Prediction and Actual for All Targets (MultiOutput SVR)')
plt.xlabel('Data Index (Time)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plot_compare_path = os.path.join(output_folder, f'plot_compare_models_MultiSVR.png')
plt.savefig(plot_compare_path)
plt.show()
print(f"Comparison plot for all targets saved at: {plot_compare_path}")

# 11. Multistep Forecasting 20 steps ahead (autoregressive)
n_forecast = 20
future_forecast = {kolom: [] for kolom in target_cols}
last_known = X_test.iloc[-1].values.reshape(1, -1)

input_window = last_known.copy()
for step in range(n_forecast):
    input_scaled = scaler_X.transform(input_window)
    y_pred_scaled = best_model.predict(input_scaled)
    y_pred = scaler_Y.inverse_transform(y_pred_scaled).ravel()
    for i, kolom in enumerate(target_cols):
        future_forecast[kolom].append(y_pred[i])
    # Update lag features for all targets
    temp_df = pd.DataFrame(input_window, columns=final_feature_cols)
    for i, kolom in enumerate(target_cols):
        for lag in range(n_lag, 1, -1):
            temp_df[f'{kolom}_lag{lag}'] = temp_df[f'{kolom}_lag{lag-1}']
        temp_df[f'{kolom}_lag1'] = y_pred[i]
    input_window = temp_df.values

# 12. Save forecasting results to CSV
future_df = pd.DataFrame(future_forecast)
future_df.index = np.arange(len(df), len(df) + n_forecast)
future_path = os.path.join(output_folder, 'forecast_MultiSVR_20steps11.csv')
future_df.to_csv(future_path, index_label='Index')
print(f"Forecast 20 steps ahead saved to: {future_path}")

# 13. Plot forecasting
plt.figure(figsize=(12, 6))
for kolom in target_cols:
    plt.plot(np.arange(len(df)), df[kolom], label=f'History {kolom}')
    plt.plot(np.arange(len(df), len(df)+n_forecast), future_forecast[kolom], '--', label=f'Forecast {kolom}')
plt.title('MultiOutput SVR - Multistep Forecasting 20 Steps Ahead')
plt.xlabel('Data Index (Time)')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plot_forecast_path = os.path.join(output_folder, 'plot_forecast_MultiSVR_20steps11.png')
plt.savefig(plot_forecast_path)
plt.show()
print(f"Forecast plot saved at: {plot_forecast_path}")
#!/usr/bin/env python3
"""
Manual Training Script for ESense SVR Model

This script allows you to train the SVR model manually without using the API.
Useful for batch training, testing, or scheduled training jobs.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import requests
from datetime import datetime
import traceback
import argparse
import json

# Google Sheets Configuration
GOOGLE_SHEETS_API_KEY = 'AIzaSyAUm4LRM5eWCLtopXmdDAP8ewuouWtTsvY'
SPREADSHEET_ID = '1bcU9IGJOetAxZVbttzRv-Fa3wE4VEGDyy3HlLPbQHWw'
SHEET_NAME = 'Sheet1'
SHEETS_API_URL = f'https://sheets.googleapis.com/v4/spreadsheets/{SPREADSHEET_ID}/values/{SHEET_NAME}!A:L?key={GOOGLE_SHEETS_API_KEY}&majorDimension=ROWS'

# Model and scaler file paths
MODEL_PATH = 'trained_svr_model.joblib'
SCALER_X_PATH = 'scaler_x.joblib'
SCALER_Y_PATH = 'scaler_y.joblib'
FEATURE_COLS_PATH = 'feature_columns.joblib'
TRAINING_LOG_PATH = 'training_log.json'

def fetch_data_from_sheets():
    """Fetch data from Google Sheets"""
    print("📊 Fetching data from Google Sheets...")
    try:
        response = requests.get(SHEETS_API_URL)
        response.raise_for_status()
        data = response.json()
        
        if 'values' not in data:
            print("❌ No data found in the spreadsheet")
            return None
            
        values = data['values']
        if len(values) < 2:  # Need at least header + 1 data row
            print("❌ Insufficient data: Need at least header + 1 data row")
            return None
            
        # Create DataFrame
        headers = values[0]
        rows = values[1:]
        
        print(f"📋 Found {len(rows)} raw rows in spreadsheet")
        
        # Filter out empty rows
        rows = [row for row in rows if len(row) >= len(headers) and any(cell.strip() for cell in row)]
        
        if not rows:
            print("❌ No valid data rows found after filtering")
            return None
            
        print(f"✅ {len(rows)} valid rows after filtering empty rows")
        
        # Pad rows to match header length
        for i, row in enumerate(rows):
            while len(row) < len(headers):
                row.append('')
        
        df = pd.DataFrame(rows, columns=headers)
        print(f"📊 DataFrame created with shape: {df.shape}")
        print(f"📋 Columns: {list(df.columns)}")
        
        # Convert numeric columns
        numeric_cols = ['Temperature', 'Humidity', 'CH4', 'NH3', 'CO2', 'H2S', 'pH', 'RED', 'GREEN', 'BLUE']
        print(f"🔢 Converting numeric columns: {numeric_cols}")
        
        for col in numeric_cols:
            if col in df.columns:
                before_count = len(df)
                df[col] = pd.to_numeric(df[col], errors='coerce')
                nan_count = df[col].isna().sum()
                if nan_count > 0:
                    print(f"⚠️  {col}: {nan_count} invalid values converted to NaN")
            else:
                print(f"❌ Missing column: {col}")
        
        # Remove rows with any NaN values in numeric columns
        before_dropna = len(df)
        df = df.dropna(subset=numeric_cols)
        after_dropna = len(df)
        
        if before_dropna != after_dropna:
            print(f"🗑️  Removed {before_dropna - after_dropna} rows with NaN values")
        
        print(f"✅ Final dataset: {len(df)} rows with complete data")
        
        if len(df) == 0:
            print("❌ No valid data remaining after cleaning")
            return None
            
        # Show basic statistics
        print("\n📊 Dataset Statistics:")
        for col in ['Temperature', 'Humidity', 'CH4', 'NH3', 'CO2', 'H2S', 'pH']:
            if col in df.columns:
                print(f"   {col}: {df[col].min():.2f} - {df[col].max():.2f} (avg: {df[col].mean():.2f})")
        
        for col in ['RED', 'GREEN', 'BLUE']:
            if col in df.columns:
                print(f"   {col}: {df[col].min():.0f} - {df[col].max():.0f} (avg: {df[col].mean():.1f})")
        
        return df
        
    except Exception as e:
        print(f"❌ Error fetching data from sheets: {e}")
        traceback.print_exc()
        return None

def create_features(df):
    """Create time series features from the dataframe"""
    print("\n🔧 Creating features...")
    
    # Define columns
    target_cols = ['RED', 'GREEN', 'BLUE']
    base_feature_cols = ['Temperature', 'Humidity', 'CH4', 'CO2', 'H2S', 'NH3', 'pH']
    
    initial_rows = len(df)
    print(f"📊 Starting with {initial_rows} rows")
    
    # Feature engineering - same as training script
    print("🔧 Creating engineered features...")
    df['Temp_x_Humidity'] = df['Temperature'] * df['Humidity']
    df['CO2_x_CH4'] = df['CO2'] * df['CH4']
    df['NH3_x_H2S'] = df['NH3'] * df['H2S']
    df['CO2_per_CH4'] = df['CO2'] / (df['CH4'] + 1e-8)
    df['NH3_per_H2S'] = df['NH3'] / (df['H2S'] + 1e-8)
    df['log_CO2'] = np.log(df['CO2'] + 1e-8)
    df['log_CH4'] = np.log(df['CH4'] + 1e-8)
    df['log_H2S'] = np.log(df['H2S'] + 1e-8)
    df['log_NH3'] = np.log(df['NH3'] + 1e-8)
    df['Temperature2'] = df['Temperature'] ** 2
    df['Humidity2'] = df['Humidity'] ** 2
    
    feature_cols = [
        'Temperature', 'Humidity', 'CH4', 'CO2', 'H2S', 'NH3', 'pH',
        'Temp_x_Humidity', 'CO2_x_CH4', 'NH3_x_H2S', 'CO2_per_CH4', 'NH3_per_H2S',
        'log_CO2', 'log_CH4', 'log_H2S', 'log_NH3', 'Temperature2', 'Humidity2'
    ]
    
    # Time series features
    print("🕒 Creating time series features (lag, rolling, diff)...")
    n_lag = 12
    
    # Lag features
    print(f"   📈 Creating {n_lag} lag features...")
    for lag in range(1, n_lag + 1):
        for col in feature_cols + target_cols:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
    
    # Rolling features
    print("   📊 Creating rolling window features...")
    for col in feature_cols + target_cols:
        df[f'{col}_roll3'] = df[col].rolling(window=3).mean()
        df[f'{col}_roll7'] = df[col].rolling(window=7).mean()
        df[f'{col}_diff1'] = df[col].diff(1)
    
    # Drop NaN values created by time series features
    before_dropna = len(df)
    df = df.dropna().reset_index(drop=True)
    after_dropna = len(df)
    
    print(f"🗑️  Removed {before_dropna - after_dropna} rows due to time series feature creation")
    print(f"✅ Final processed dataset: {after_dropna} rows")
    
    # Create final feature column list
    lag_feature_cols = []
    for lag in range(1, n_lag + 1):
        lag_feature_cols += [f'{col}_lag{lag}' for col in feature_cols + target_cols]
    
    roll_feature_cols = [f'{col}_roll3' for col in feature_cols + target_cols] + [f'{col}_roll7' for col in feature_cols + target_cols]
    diff_feature_cols = [f'{col}_diff1' for col in feature_cols + target_cols]
    
    final_feature_cols = feature_cols + lag_feature_cols + roll_feature_cols + diff_feature_cols
    
    print(f"🔧 Total features created: {len(final_feature_cols)}")
    print(f"   - Base features: {len(feature_cols)}")
    print(f"   - Lag features: {len(lag_feature_cols)}")
    print(f"   - Rolling features: {len(roll_feature_cols)}")
    print(f"   - Diff features: {len(diff_feature_cols)}")
    
    return df, final_feature_cols, target_cols

def train_model(df_processed, final_feature_cols, target_cols, hyperparameter_tuning=True):
    """Train the SVR model"""
    print("\n🤖 Training SVR Model...")
    
    # Prepare data
    X = df_processed[final_feature_cols]
    Y = df_processed[target_cols]
    
    print(f"📊 Training data shape: X={X.shape}, Y={Y.shape}")
    
    # Split data (time order)
    test_size = 0.2
    test_len = int(len(df_processed) * test_size)
    X_train, X_test = X.iloc[:-test_len], X.iloc[-test_len:]
    Y_train, Y_test = Y.iloc[:-test_len], Y.iloc[-test_len:]
    
    print(f"📊 Train set: {X_train.shape[0]} samples")
    print(f"📊 Test set: {X_test.shape[0]} samples")
    
    # Scaling
    print("⚖️  Scaling features...")
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    Y_train_scaled = scaler_Y.fit_transform(Y_train)
    Y_test_scaled = scaler_Y.transform(Y_test)
    
    if hyperparameter_tuning:
        # Model training with GridSearch
        print("🔍 Performing hyperparameter tuning...")
        tscv = TimeSeriesSplit(n_splits=3)
        param_grid_svr = {
            'estimator__C': [0.1, 1, 10],
            'estimator__gamma': ['scale', 'auto'],
            'estimator__kernel': ['rbf', 'linear']
        }
        
        base_svr = SVR()
        multi_svr = MultiOutputRegressor(base_svr)
        grid_search = GridSearchCV(
            multi_svr,
            param_grid_svr,
            cv=tscv,
            scoring='r2',
            n_jobs=-1,
            verbose=1
        )
        
        print("🚀 Starting GridSearch training...")
        grid_search.fit(X_train_scaled, Y_train_scaled)
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"✅ Best parameters found: {best_params}")
    else:
        # Train with default parameters
        print("🚀 Training with default parameters...")
        base_svr = SVR()
        best_model = MultiOutputRegressor(base_svr)
        best_model.fit(X_train_scaled, Y_train_scaled)
        best_params = {"estimator__C": 1.0, "estimator__gamma": "scale", "estimator__kernel": "rbf"}
    
    # Evaluate model
    print("📊 Evaluating model performance...")
    Y_pred_scaled = best_model.predict(X_test_scaled)
    Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
    
    # Calculate metrics
    evaluation_results = {}
    print("\n📈 Model Performance:")
    print("-" * 50)
    
    for i, col in enumerate(target_cols):
        y_true = Y_test[col].values
        y_pred = Y_pred[:, i]
        
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        evaluation_results[col] = {
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse),
            'R2': float(r2)
        }
        
        print(f"{col}:")
        print(f"  MAE  : {mae:.4f}")
        print(f"  MSE  : {mse:.4f}")
        print(f"  RMSE : {rmse:.4f}")
        print(f"  R²   : {r2:.4f}")
        print()
    
    return best_model, scaler_X, scaler_Y, best_params, evaluation_results

def save_model_and_log(model, scaler_X, scaler_Y, feature_cols, best_params, evaluation_results, training_data_size):
    """Save model, scalers, and training log"""
    print("💾 Saving model and training log...")
    
    # Save model and scalers
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler_X, SCALER_X_PATH)
    joblib.dump(scaler_Y, SCALER_Y_PATH)
    joblib.dump(feature_cols, FEATURE_COLS_PATH)
    
    # Create training log
    training_log = {
        'timestamp': datetime.now().isoformat(),
        'training_data_size': training_data_size,
        'feature_count': len(feature_cols),
        'best_params': best_params,
        'evaluation': evaluation_results,
        'model_files': {
            'model': MODEL_PATH,
            'scaler_x': SCALER_X_PATH,
            'scaler_y': SCALER_Y_PATH,
            'feature_cols': FEATURE_COLS_PATH
        }
    }
    
    # Save training log
    with open(TRAINING_LOG_PATH, 'w') as f:
        json.dump(training_log, f, indent=2)
    
    print(f"✅ Model saved to: {MODEL_PATH}")
    print(f"✅ Scalers saved to: {SCALER_X_PATH}, {SCALER_Y_PATH}")
    print(f"✅ Feature columns saved to: {FEATURE_COLS_PATH}")
    print(f"✅ Training log saved to: {TRAINING_LOG_PATH}")

def main():
    parser = argparse.ArgumentParser(description='Manual SVR Model Training for ESense')
    parser.add_argument('--no-hyperparameter-tuning', action='store_true', 
                       help='Skip hyperparameter tuning (faster training)')
    parser.add_argument('--min-data-size', type=int, default=50,
                       help='Minimum data size required for training (default: 50)')
    
    args = parser.parse_args()
    
    print("🚀 ESense SVR Manual Training Script")
    print("=" * 50)
    
    try:
        # Step 1: Fetch data
        df = fetch_data_from_sheets()
        if df is None or len(df) < args.min_data_size:
            print(f"❌ Insufficient data for training. Need at least {args.min_data_size} rows of valid data.")
            print(f"   Current data size: {len(df) if df is not None else 0}")
            return False
        
        # Step 2: Create features
        df_processed, final_feature_cols, target_cols = create_features(df)
        
        if len(df_processed) < 20:
            print("❌ Insufficient data after feature engineering. Need more historical data.")
            print(f"   Processed data size: {len(df_processed)}")
            return False
        
        # Step 3: Train model
        model, scaler_X, scaler_Y, best_params, evaluation_results = train_model(
            df_processed, final_feature_cols, target_cols, 
            hyperparameter_tuning=not args.no_hyperparameter_tuning
        )
        
        # Step 4: Save everything
        save_model_and_log(model, scaler_X, scaler_Y, final_feature_cols, 
                          best_params, evaluation_results, len(df_processed))
        
        print("\n🎉 Training completed successfully!")
        print("=" * 50)
        print(f"📊 Training data size: {len(df_processed)}")
        print(f"🔧 Feature count: {len(final_feature_cols)}")
        print(f"⏰ Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = main()
    exit(0 if success else 1) 
#!/usr/bin/env python3
"""
Enhanced Manual Training Script for ESense SVR Model with Preprocessing

This script includes preprocessing steps before training:
1. Data resampling to 1-minute intervals
2. Outlier detection and removal
3. Missing value imputation
4. Then proceeds with model training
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
PREPROCESSED_DATA_PATH = 'preprocessed_data.xlsx'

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
        print(f"📊 Raw DataFrame created with shape: {df.shape}")
        print(f"📋 Columns: {list(df.columns)}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error fetching data from sheets: {e}")
        traceback.print_exc()
        return None

def preprocess_data(df):
    """
    Advanced preprocessing step including:
    1. Date parsing and resampling
    2. Outlier detection and removal
    3. Missing value imputation
    4. Data type conversion
    """
    print("\n🔧 Starting Advanced Preprocessing...")
    
    # Map column names to standard format
    column_mapping = {
        'CH4': 'MQ4',
        'NH3': 'MQ135', 
        'CO2': 'MQ136',
        'H2S': 'MQ1352'
    }
    
    # Rename columns if they exist in the old format
    for old_name, new_name in column_mapping.items():
        if old_name in df.columns and new_name not in df.columns:
            df = df.rename(columns={old_name: new_name})
            print(f"🔄 Renamed column: {old_name} -> {new_name}")
    
    # Define numeric columns
    numeric_cols = ['Temperature', 'Humidity', 'MQ4', 'MQ135', 'MQ136', 'MQ1352', 'pH', 'RED', 'GREEN', 'BLUE']
    
    # Convert numeric columns
    print(f"🔢 Converting numeric columns: {numeric_cols}")
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                print(f"⚠️  {col}: {nan_count} invalid values converted to NaN")
        else:
            print(f"❌ Missing column: {col}")
            return None
    
    # Handle Date column if it exists
    if 'Date' in df.columns:
        print("📅 Processing Date column...")
        try:
            # Try different date formats
            df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
            
            # Remove rows with invalid dates
            before_date_filter = len(df)
            df = df.dropna(subset=['Date'])
            after_date_filter = len(df)
            
            if before_date_filter != after_date_filter:
                print(f"🗑️  Removed {before_date_filter - after_date_filter} rows with invalid dates")
            
            if len(df) == 0:
                print("❌ No valid dates found")
                return None
                
            # Sort by date and set as index
            df = df.sort_values('Date')
            df.set_index('Date', inplace=True)
            
            print(f"📅 Date range: {df.index.min()} to {df.index.max()}")
            
            # Resample to 1-minute intervals (take first value)
            print("⏱️  Resampling data to 1-minute intervals...")
            df_resampled = df.resample('1T').first().dropna()
            df_resampled.reset_index(inplace=True)
            
            print(f"📊 After resampling: {len(df_resampled)} rows")
            df = df_resampled
            
        except Exception as e:
            print(f"❌ Error processing dates: {e}")
            print("📅 Continuing without date processing...")
            if 'Date' in df.columns:
                df = df.drop('Date', axis=1)
    
    # Outlier detection and removal
    print("🚨 Detecting and handling outliers...")
    
    outlier_rules = {
        'MQ4': {'max': 100, 'min': 0},
        'pH': {'max': 14, 'min': 0},
        'Temperature': {'max': 60, 'min': -10},
        'Humidity': {'max': 100, 'min': 0}
    }
    
    outliers_removed = 0
    for col, limits in outlier_rules.items():
        if col in df.columns:
            # Count outliers
            outlier_mask = (df[col] > limits['max']) | (df[col] < limits['min'])
            outlier_count = outlier_mask.sum()
            
            if outlier_count > 0:
                print(f"🚨 {col}: Found {outlier_count} outliers (outside {limits['min']}-{limits['max']})")
                df.loc[outlier_mask, col] = np.nan
                outliers_removed += outlier_count
    
    print(f"✅ Total outliers set to NaN: {outliers_removed}")
    
    # Missing value imputation
    print("🔧 Handling missing values...")
    
    # Count missing values before imputation
    missing_before = df[numeric_cols].isna().sum().sum()
    print(f"📊 Missing values before imputation: {missing_before}")
    
    if missing_before > 0:
        # Use median imputation for each column
        medians = df[numeric_cols].median()
        df[numeric_cols] = df[numeric_cols].fillna(medians)
        
        missing_after = df[numeric_cols].isna().sum().sum()
        print(f"✅ Missing values after imputation: {missing_after}")
        
        # Show imputation values
        print("🔧 Imputation values (median):")
        for col in numeric_cols:
            if not pd.isna(medians[col]):
                print(f"   {col}: {medians[col]:.2f}")
    
    # Final data validation
    print("✅ Final data validation...")
    
    # Remove any remaining rows with NaN values
    before_final_clean = len(df)
    df = df.dropna(subset=numeric_cols)
    after_final_clean = len(df)
    
    if before_final_clean != after_final_clean:
        print(f"🗑️  Removed {before_final_clean - after_final_clean} rows in final cleaning")
    
    print(f"✅ Final preprocessed dataset: {len(df)} rows")
    
    if len(df) == 0:
        print("❌ No valid data remaining after preprocessing")
        return None
    
    # Save preprocessed data
    try:
        df.to_excel(PREPROCESSED_DATA_PATH, index=False)
        print(f"💾 Preprocessed data saved to: {PREPROCESSED_DATA_PATH}")
    except Exception as e:
        print(f"⚠️  Could not save preprocessed data: {e}")
    
    # Show final statistics
    print("\n📊 Preprocessed Dataset Statistics:")
    for col in ['Temperature', 'Humidity', 'MQ4', 'MQ135', 'MQ136', 'MQ1352', 'pH']:
        if col in df.columns:
            print(f"   {col}: {df[col].min():.2f} - {df[col].max():.2f} (avg: {df[col].mean():.2f})")
    
    for col in ['RED', 'GREEN', 'BLUE']:
        if col in df.columns:
            print(f"   {col}: {df[col].min():.0f} - {df[col].max():.0f} (avg: {df[col].mean():.1f})")
    
    return df

def create_features(df):
    """Create time series features from the preprocessed dataframe"""
    print("\n🔧 Creating advanced features...")
    
    # Map back to training column names for compatibility
    column_mapping = {
        'MQ4': 'CH4',
        'MQ135': 'NH3',
        'MQ136': 'CO2', 
        'MQ1352': 'H2S'
    }
    
    # Rename columns back for feature creation
    for old_name, new_name in column_mapping.items():
        if old_name in df.columns:
            df = df.rename(columns={old_name: new_name})
    
    # Define columns
    target_cols = ['RED', 'GREEN', 'BLUE']
    base_feature_cols = ['Temperature', 'Humidity', 'CH4', 'CO2', 'H2S', 'NH3', 'pH']
    
    initial_rows = len(df)
    print(f"📊 Starting feature engineering with {initial_rows} rows")
    
    # Advanced feature engineering
    print("🔧 Creating engineered features...")
    
    # Interaction features
    df['Temp_x_Humidity'] = df['Temperature'] * df['Humidity']
    df['CO2_x_CH4'] = df['CO2'] * df['CH4']
    df['NH3_x_H2S'] = df['NH3'] * df['H2S']
    
    # Ratio features (with small epsilon to avoid division by zero)
    eps = 1e-8
    df['CO2_per_CH4'] = df['CO2'] / (df['CH4'] + eps)
    df['NH3_per_H2S'] = df['NH3'] / (df['H2S'] + eps)
    df['Gas_Total'] = df['CO2'] + df['CH4'] + df['NH3'] + df['H2S']
    
    # Log features (for skewed distributions)
    for col in ['CO2', 'CH4', 'H2S', 'NH3']:
        df[f'log_{col}'] = np.log(df[col] + eps)
    
    # Polynomial features
    df['Temperature2'] = df['Temperature'] ** 2
    df['Humidity2'] = df['Humidity'] ** 2
    df['pH2'] = df['pH'] ** 2
    
    # Environmental comfort indices
    df['Heat_Index'] = df['Temperature'] * (1 + 0.1 * df['Humidity'])
    df['Air_Quality_Index'] = (df['CO2'] + df['NH3'] + df['H2S']) / 3
    
    feature_cols = [
        'Temperature', 'Humidity', 'CH4', 'CO2', 'H2S', 'NH3', 'pH',
        'Temp_x_Humidity', 'CO2_x_CH4', 'NH3_x_H2S', 'CO2_per_CH4', 'NH3_per_H2S', 'Gas_Total',
        'log_CO2', 'log_CH4', 'log_H2S', 'log_NH3', 'Temperature2', 'Humidity2', 'pH2',
        'Heat_Index', 'Air_Quality_Index'
    ]
    
    # Time series features
    print("🕒 Creating time series features...")
    n_lag = 12
    
    # Lag features
    print(f"   📈 Creating {n_lag} lag features...")
    for lag in range(1, n_lag + 1):
        for col in feature_cols + target_cols:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
    
    # Rolling window features
    print("   📊 Creating rolling window features...")
    windows = [3, 7, 12]
    for window in windows:
        for col in feature_cols + target_cols:
            df[f'{col}_roll{window}_mean'] = df[col].rolling(window=window).mean()
            df[f'{col}_roll{window}_std'] = df[col].rolling(window=window).std()
    
    # Differential features
    print("   📈 Creating differential features...")
    for col in feature_cols + target_cols:
        df[f'{col}_diff1'] = df[col].diff(1)
        df[f'{col}_diff2'] = df[col].diff(2)
    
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
    
    roll_feature_cols = []
    for window in windows:
        roll_feature_cols += [f'{col}_roll{window}_mean' for col in feature_cols + target_cols]
        roll_feature_cols += [f'{col}_roll{window}_std' for col in feature_cols + target_cols]
    
    diff_feature_cols = []
    for col in feature_cols + target_cols:
        diff_feature_cols += [f'{col}_diff1', f'{col}_diff2']
    
    final_feature_cols = feature_cols + lag_feature_cols + roll_feature_cols + diff_feature_cols
    
    print(f"🔧 Total features created: {len(final_feature_cols)}")
    print(f"   - Base + engineered features: {len(feature_cols)}")
    print(f"   - Lag features: {len(lag_feature_cols)}")
    print(f"   - Rolling features: {len(roll_feature_cols)}")
    print(f"   - Differential features: {len(diff_feature_cols)}")
    
    return df, final_feature_cols, target_cols

def train_model(df_processed, final_feature_cols, target_cols, hyperparameter_tuning=True):
    """Train the SVR model with enhanced hyperparameter search"""
    print("\n🤖 Training Enhanced SVR Model...")
    
    # Prepare data
    X = df_processed[final_feature_cols]
    Y = df_processed[target_cols]
    
    print(f"📊 Training data shape: X={X.shape}, Y={Y.shape}")
    
    # Time series split
    test_size = 0.2
    test_len = int(len(df_processed) * test_size)
    X_train, X_test = X.iloc[:-test_len], X.iloc[-test_len:]
    Y_train, Y_test = Y.iloc[:-test_len], Y.iloc[-test_len:]
    
    print(f"📊 Train set: {X_train.shape[0]} samples")
    print(f"📊 Test set: {X_test.shape[0]} samples")
    
    # Feature scaling
    print("⚖️  Scaling features...")
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    Y_train_scaled = scaler_Y.fit_transform(Y_train)
    Y_test_scaled = scaler_Y.transform(Y_test)
    
    if hyperparameter_tuning:
        # Enhanced hyperparameter grid
        print("🔍 Performing enhanced hyperparameter tuning...")
        tscv = TimeSeriesSplit(n_splits=3)
        param_grid_svr = {
            'estimator__C': [0.1, 1, 10, 100],
            'estimator__gamma': ['scale', 'auto', 0.001, 0.01],
            'estimator__kernel': ['rbf', 'linear', 'poly'],
            'estimator__epsilon': [0.01, 0.1, 0.2]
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
        best_score = grid_search.best_score_
        
        print(f"✅ Best parameters found: {best_params}")
        print(f"✅ Best cross-validation R² score: {best_score:.4f}")
    else:
        # Train with optimized default parameters
        print("🚀 Training with optimized default parameters...")
        base_svr = SVR(C=10, gamma='scale', kernel='rbf', epsilon=0.1)
        best_model = MultiOutputRegressor(base_svr)
        best_model.fit(X_train_scaled, Y_train_scaled)
        best_params = {"estimator__C": 10, "estimator__gamma": "scale", "estimator__kernel": "rbf", "estimator__epsilon": 0.1}
    
    # Evaluate model
    print("📊 Evaluating model performance...")
    Y_pred_scaled = best_model.predict(X_test_scaled)
    Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
    
    # Calculate comprehensive metrics
    evaluation_results = {}
    print("\n📈 Model Performance:")
    print("-" * 60)
    
    overall_r2_scores = []
    for i, col in enumerate(target_cols):
        y_true = Y_test[col].values
        y_pred = Y_pred[:, i]
        
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        overall_r2_scores.append(r2)
        
        evaluation_results[col] = {
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse),
            'R2': float(r2),
            'MAPE': float(mape)
        }
        
        print(f"{col}:")
        print(f"  MAE  : {mae:.4f}")
        print(f"  MSE  : {mse:.4f}")
        print(f"  RMSE : {rmse:.4f}")
        print(f"  R²   : {r2:.4f}")
        print(f"  MAPE : {mape:.2f}%")
        print()
    
    # Overall performance
    overall_r2 = np.mean(overall_r2_scores)
    evaluation_results['overall'] = {
        'mean_R2': float(overall_r2),
        'feature_count': len(final_feature_cols),
        'training_samples': len(X_train)
    }
    
    print(f"🎯 Overall Mean R²: {overall_r2:.4f}")
    
    return best_model, scaler_X, scaler_Y, best_params, evaluation_results

def save_model_and_log(model, scaler_X, scaler_Y, feature_cols, best_params, evaluation_results, training_data_size):
    """Save model, scalers, and comprehensive training log"""
    print("💾 Saving model and comprehensive training log...")
    
    # Save model and scalers
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler_X, SCALER_X_PATH)
    joblib.dump(scaler_Y, SCALER_Y_PATH)
    joblib.dump(feature_cols, FEATURE_COLS_PATH)
    
    # Create comprehensive training log
    training_log = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'script_version': '2.0_enhanced',
            'preprocessing_enabled': True
        },
        'data_info': {
            'training_data_size': training_data_size,
            'feature_count': len(feature_cols),
            'preprocessed_data_file': PREPROCESSED_DATA_PATH
        },
        'model_config': {
            'model_type': 'SVR_MultiOutput',
            'best_params': best_params,
        },
        'performance': evaluation_results,
        'files': {
            'model': MODEL_PATH,
            'scaler_x': SCALER_X_PATH,
            'scaler_y': SCALER_Y_PATH,
            'feature_cols': FEATURE_COLS_PATH,
            'preprocessed_data': PREPROCESSED_DATA_PATH
        },
        'feature_engineering': {
            'lag_features': 12,
            'rolling_windows': [3, 7, 12],
            'differential_orders': [1, 2],
            'interaction_features': True,
            'polynomial_features': True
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
    parser = argparse.ArgumentParser(description='Enhanced SVR Model Training for ESense with Preprocessing')
    parser.add_argument('--no-hyperparameter-tuning', action='store_true', 
                       help='Skip hyperparameter tuning (faster training)')
    parser.add_argument('--min-data-size', type=int, default=50,
                       help='Minimum data size required for training (default: 50)')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip advanced preprocessing step')
    
    args = parser.parse_args()
    
    print("🚀 ESense Enhanced SVR Training Script v2.0")
    print("=" * 60)
    print("🔧 Features: Advanced Preprocessing + Enhanced Feature Engineering")
    print("=" * 60)
    
    try:
        # Step 1: Fetch data
        df = fetch_data_from_sheets()
        if df is None or len(df) < 10:
            print(f"❌ Insufficient raw data for processing.")
            print(f"   Current raw data size: {len(df) if df is not None else 0}")
            return False
        
        # Step 2: Advanced preprocessing
        if not args.skip_preprocessing:
            df_processed = preprocess_data(df)
            if df_processed is None or len(df_processed) < args.min_data_size:
                print(f"❌ Insufficient data after preprocessing. Need at least {args.min_data_size} rows.")
                print(f"   Current preprocessed data size: {len(df_processed) if df_processed is not None else 0}")
                return False
        else:
            print("⚠️  Skipping preprocessing step")
            df_processed = df
        
        # Step 3: Feature engineering
        df_featured, final_feature_cols, target_cols = create_features(df_processed)
        
        if len(df_featured) < 20:
            print("❌ Insufficient data after feature engineering. Need more historical data.")
            print(f"   Featured data size: {len(df_featured)}")
            return False
        
        # Step 4: Model training
        model, scaler_X, scaler_Y, best_params, evaluation_results = train_model(
            df_featured, final_feature_cols, target_cols, 
            hyperparameter_tuning=not args.no_hyperparameter_tuning
        )
        
        # Step 5: Save everything
        save_model_and_log(model, scaler_X, scaler_Y, final_feature_cols, 
                          best_params, evaluation_results, len(df_featured))
        
        print("\n🎉 Enhanced Training Completed Successfully!")
        print("=" * 60)
        print(f"📊 Final training data size: {len(df_featured)}")
        print(f"🔧 Total features created: {len(final_feature_cols)}")
        print(f"🎯 Overall performance: {evaluation_results.get('overall', {}).get('mean_R2', 0):.4f}")
        print(f"⏰ Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)
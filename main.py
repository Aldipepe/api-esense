from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, validator
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os, time
import requests
from datetime import datetime
import traceback
from typing import Dict, Any, List, Optional
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="ESense API Backend",
    description="Backend API untuk prediksi RGB berdasarkan data sensor menggunakan model SVR",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Google Sheets Configuration - same as Flutter app
GOOGLE_SHEETS_API_KEY = 'AIzaSyAUm4LRM5eWCLtopXmdDAP8ewuouWtTsvY'
SPREADSHEET_ID = '1bcU9IGJOetAxZVbttzRv-Fa3wE4VEGDyy3HlLPbQHWw'
SHEET_NAME = 'Sheet1'
SHEETS_API_URL = f'https://sheets.googleapis.com/v4/spreadsheets/{SPREADSHEET_ID}/values/{SHEET_NAME}!A:L?key={GOOGLE_SHEETS_API_KEY}&majorDimension=ROWS'

# Model and scaler file paths
MODEL_PATH = 'trained_svr_model.joblib'
SCALER_X_PATH = 'scaler_x.joblib'
SCALER_Y_PATH = 'scaler_y.joblib'
FEATURE_COLS_PATH = 'feature_columns.joblib'

_cached_model = None
_cached_scaler_X = None
_cached_scaler_Y = None
_cached_feature_cols = None

class SensorData(BaseModel):
    Temperature: float
    Humidity: float
    CH4: float
    NH3: float
    CO2: float
    H2S: float
    pH: float

class PredictRequest(BaseModel):
    sensor_data: SensorData
    id_tools: Optional[str] = None
    n_steps: Optional[int] = 1  # Default 1 step
    
    @validator('n_steps')
    def validate_n_steps(cls, v):
        if v < 1:
            raise ValueError('n_steps must be at least 1')
        if v > 120:
            raise ValueError('n_steps cannot exceed 120')
        return v

class RGBPrediction(BaseModel):
    RED: int
    GREEN: int
    BLUE: int

class SensorHistory(BaseModel):
    timestamp: str
    CH4: float
    H2S: float
    NH3: float
    CO2: float

class RGBPredictionStep(BaseModel):
    step: int
    RED: int
    GREEN: int
    BLUE: int
    confidence: Optional[float] = None

class MultiStepPredictionResponse(BaseModel):
    success: bool
    predictions: List[RGBPredictionStep]
    input_data: SensorData
    sensor_history: List[SensorHistory]
    n_steps: int
    timestamp: str
    timing_info: Optional[Dict[str, float]] = None

# Add simplified response for final step only
class FinalStepPredictionResponse(BaseModel):
    success: bool
    prediction: RGBPrediction  # Only final RGB result
    input_data: SensorData
    sensor_history: List[SensorHistory]
    n_steps: int
    final_step_confidence: Optional[float] = None
    timestamp: str
    timing_info: Optional[Dict[str, float]] = None

class EnhancedPredictionResponse(BaseModel):
    success: bool
    prediction: RGBPrediction
    input_data: SensorData
    sensor_history: List[SensorHistory]
    timestamp: str

class PredictionResponse(BaseModel):
    success: bool
    prediction: RGBPrediction
    input_data: SensorData
    timestamp: str

class TrainingResponse(BaseModel):
    success: bool
    message: str
    best_params: Dict[str, Any]
    evaluation: Dict[str, Dict[str, float]]
    training_data_size: int
    feature_count: int
    timestamp: str

class ModelStatus(BaseModel):
    model_exists: bool
    model_files: Dict[str, bool]

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    google_sheets_config: Dict[str, str]

class SensorHistoryResponse(BaseModel):
    success: bool
    sensor_history: List[SensorHistory]
    id_tools: Optional[str] = None
    limit: int
    timestamp: str
    message: str

def load_cached_model():
    global _cached_model, _cached_scaler_X, _cached_scaler_Y, _cached_feature_cols
    
    if _cached_model is None:
        _cached_model = joblib.load(MODEL_PATH)
        _cached_scaler_X = joblib.load(SCALER_X_PATH)
        _cached_scaler_Y = joblib.load(SCALER_Y_PATH)
        _cached_feature_cols = joblib.load(FEATURE_COLS_PATH)
    
    return _cached_model, _cached_scaler_X, _cached_scaler_Y, _cached_feature_cols

def clear_model_cache():
    """Clear the model cache (useful for model updates)"""
    global _cached_model, _cached_scaler_X, _cached_scaler_Y, _cached_feature_cols
    _cached_model = None
    _cached_scaler_X = None
    _cached_scaler_Y = None
    _cached_feature_cols = None
    print("Model cache cleared!")

def create_multistep_feature_vector(data, feature_cols, historical_data=None):
    """
    Create feature vector for multi-step prediction
    Uses historical data if available, otherwise uses current data as baseline
    """
    # Base features
    base_vals = np.array([
        data['Temperature'], data['Humidity'], data['CH4'], 
        data['NH3'], data['CO2'], data['H2S'], data['pH']
    ])
    
    # Engineered features
    temp, humidity, ch4, nh3, co2, h2s, ph = base_vals
    
    engineered_features = np.array([
        temp * humidity,           # Temp_x_Humidity
        co2 * ch4,                # CO2_x_CH4
        nh3 * h2s,                # NH3_x_H2S
        co2 / (ch4 + 1e-8),       # CO2_per_CH4
        nh3 / (h2s + 1e-8),       # NH3_per_H2S
        np.log(co2 + 1e-8),       # log_CO2
        np.log(ch4 + 1e-8),       # log_CH4
        np.log(h2s + 1e-8),       # log_H2S
        np.log(nh3 + 1e-8),       # log_NH3
        temp ** 2,                # Temperature2
        humidity ** 2             # Humidity2
    ])
    
    # Combine features
    current_features = np.concatenate([base_vals, engineered_features])
    
    # Feature names
    feature_names = [
        'Temperature', 'Humidity', 'CH4', 'NH3', 'CO2', 'H2S', 'pH',
        'Temp_x_Humidity', 'CO2_x_CH4', 'NH3_x_H2S', 'CO2_per_CH4', 
        'NH3_per_H2S', 'log_CO2', 'log_CH4', 'log_H2S', 'log_NH3',
        'Temperature2', 'Humidity2'
    ]
    
    input_data = dict(zip(feature_names, current_features))
    
    # Use historical data if available, otherwise use defaults
    if historical_data is not None and len(historical_data) > 0:
        # Use last known RGB values
        last_rgb = historical_data[-1]
        input_data.update({
            'RED': last_rgb.get('RED', 128),
            'GREEN': last_rgb.get('GREEN', 128),
            'BLUE': last_rgb.get('BLUE', 128)
        })
        
        # Create lag features from historical data
        all_base_features = feature_names + ['RED', 'GREEN', 'BLUE']
        
        # Lag features (1-12)
        for lag in range(1, 13):
            for col in all_base_features:
                if lag <= len(historical_data):
                    hist_idx = -(lag)  # Get data from lag steps back
                    if hist_idx < -len(historical_data):
                        # Use current values if not enough history
                        if col in ['RED', 'GREEN', 'BLUE']:
                            input_data[f'{col}_lag{lag}'] = 128
                        else:
                            input_data[f'{col}_lag{lag}'] = input_data[col]
                    else:
                        hist_data = historical_data[hist_idx]
                        input_data[f'{col}_lag{lag}'] = hist_data.get(col, input_data.get(col, 128))
                else:
                    # Use current values if not enough history
                    if col in ['RED', 'GREEN', 'BLUE']:
                        input_data[f'{col}_lag{lag}'] = 128
                    else:
                        input_data[f'{col}_lag{lag}'] = input_data[col]
        
        # Rolling features (use available history)
        for window in [3, 7]:
            for col in all_base_features:
                # Calculate rolling mean from available history
                if len(historical_data) >= window:
                    values = [historical_data[i].get(col, input_data.get(col, 128)) 
                             for i in range(-window, 0)]
                    input_data[f'{col}_roll{window}'] = np.mean(values)
                else:
                    # Use current value if not enough history
                    input_data[f'{col}_roll{window}'] = input_data.get(col, 128)
        
        # Diff features (use last available data)
        for col in all_base_features:
            if len(historical_data) >= 1:
                last_val = historical_data[-1].get(col, input_data.get(col, 128))
                input_data[f'{col}_diff1'] = input_data.get(col, 128) - last_val
            else:
                input_data[f'{col}_diff1'] = 0
    else:
        # Use defaults if no historical data
        rgb_defaults = {'RED': 128, 'GREEN': 128, 'BLUE': 128}
        input_data.update(rgb_defaults)
        
        all_base_features = feature_names + ['RED', 'GREEN', 'BLUE']
        
        # Default lag features
        for lag in range(1, 13):
            for col in all_base_features:
                if col in rgb_defaults:
                    input_data[f'{col}_lag{lag}'] = 128
                else:
                    input_data[f'{col}_lag{lag}'] = input_data[col]
        
        # Default rolling features
        for window in [3, 7]:
            for col in all_base_features:
                if col in rgb_defaults:
                    input_data[f'{col}_roll{window}'] = 128
                else:
                    input_data[f'{col}_roll{window}'] = input_data[col]
        
        # Default diff features (all zeros)
        for col in all_base_features:
            input_data[f'{col}_diff1'] = 0
    
    # Create feature vector in correct order
    feature_vector = np.array([
        input_data.get(col, 0) for col in feature_cols
    ])
    
    return feature_vector.reshape(1, -1), input_data

def predict_multistep(model, scaler_X, scaler_Y, feature_cols, initial_data, n_steps=1, historical_data=None):
    """
    Predict multiple steps ahead using autoregressive approach
    """
    predictions = []
    current_data = initial_data.copy()
    
    # Initialize prediction history
    prediction_history = []
    if historical_data:
        prediction_history = historical_data.copy()
    
    for step in range(n_steps):
        # Create feature vector for current step
        feature_vector, feature_dict = create_multistep_feature_vector(
            current_data, feature_cols, prediction_history
        )
        
        # Scale features
        feature_vector_scaled = scaler_X.transform(feature_vector)
        
        # Make prediction
        prediction_scaled = model.predict(feature_vector_scaled)
        prediction = scaler_Y.inverse_transform(prediction_scaled)
        
        # Extract RGB values and ensure valid range
        red = max(0, min(255, int(round(prediction[0][0]))))
        green = max(0, min(255, int(round(prediction[0][1]))))
        blue = max(0, min(255, int(round(prediction[0][2]))))
        
        # Calculate confidence (based on distance from center)
        center_distance = np.sqrt((red - 128)**2 + (green - 128)**2 + (blue - 128)**2)
        max_distance = np.sqrt(3 * 128**2)  # Maximum possible distance
        confidence = max(0, 1 - (center_distance / max_distance))
        
        # Store prediction
        predictions.append(RGBPredictionStep(
            step=step + 1,
            RED=red,
            GREEN=green,
            BLUE=blue,
            confidence=round(confidence, 3)
        ))
        
        # Update prediction history with current prediction
        current_prediction = {
            'Temperature': current_data['Temperature'],
            'Humidity': current_data['Humidity'],
            'CH4': current_data['CH4'],
            'NH3': current_data['NH3'],
            'CO2': current_data['CO2'],
            'H2S': current_data['H2S'],
            'pH': current_data['pH'],
            'RED': red,
            'GREEN': green,
            'BLUE': blue
        }
        
        prediction_history.append(current_prediction)
        
        # Keep only last 12 predictions for lag features
        if len(prediction_history) > 12:
            prediction_history = prediction_history[-12:]
        
        # Optional: Add some noise/variation for next prediction
        # This can help make predictions more realistic
        if step < n_steps - 1:
            # Small random variation in sensor readings (optional)
            variation_factor = 0.01  # 1% variation
            for key in ['Temperature', 'Humidity', 'CH4', 'NH3', 'CO2', 'H2S', 'pH']:
                if key in current_data:
                    base_val = current_data[key]
                    variation = np.random.normal(0, base_val * variation_factor)
                    current_data[key] = max(0, base_val + variation)
    
    return predictions

def create_feature_vector_optimized(data, feature_cols):
    """Optimized feature engineering with vectorized operations"""
    
    # Base features - extract once
    base_vals = np.array([
        data['Temperature'], data['Humidity'], data['CH4'], 
        data['NH3'], data['CO2'], data['H2S'], data['pH']
    ])
    
    # Engineered features - vectorized calculations
    temp, humidity, ch4, nh3, co2, h2s, ph = base_vals
    
    engineered_features = np.array([
        temp * humidity,           # Temp_x_Humidity
        co2 * ch4,                # CO2_x_CH4
        nh3 * h2s,                # NH3_x_H2S
        co2 / (ch4 + 1e-8),       # CO2_per_CH4
        nh3 / (h2s + 1e-8),       # NH3_per_H2S
        np.log(co2 + 1e-8),       # log_CO2
        np.log(ch4 + 1e-8),       # log_CH4
        np.log(h2s + 1e-8),       # log_H2S
        np.log(nh3 + 1e-8),       # log_NH3
        temp ** 2,                # Temperature2
        humidity ** 2             # Humidity2
    ])
    
    # Combine base + engineered features
    current_features = np.concatenate([base_vals, engineered_features])
    
    # Create feature dictionary for mapping
    feature_names = [
        'Temperature', 'Humidity', 'CH4', 'NH3', 'CO2', 'H2S', 'pH',
        'Temp_x_Humidity', 'CO2_x_CH4', 'NH3_x_H2S', 'CO2_per_CH4', 
        'NH3_per_H2S', 'log_CO2', 'log_CH4', 'log_H2S', 'log_NH3',
        'Temperature2', 'Humidity2'
    ]
    
    input_data = dict(zip(feature_names, current_features))
    
    # Add RGB defaults for lag/rolling features
    rgb_defaults = {'RED': 128, 'GREEN': 128, 'BLUE': 128}
    input_data.update(rgb_defaults)
    
    # All base features for lag/rolling calculations
    all_base_features = feature_names + ['RED', 'GREEN', 'BLUE']
    
    # Vectorized lag features (1-12)
    for lag in range(1, 13):
        for i, col in enumerate(all_base_features):
            if col in rgb_defaults:
                input_data[f'{col}_lag{lag}'] = 128
            else:
                input_data[f'{col}_lag{lag}'] = current_features[i]
    
    # Vectorized rolling features (3, 7)
    for window in [3, 7]:
        for i, col in enumerate(all_base_features):
            if col in rgb_defaults:
                input_data[f'{col}_roll{window}'] = 128
            else:
                input_data[f'{col}_roll{window}'] = current_features[i]
    
    # Vectorized diff features (all zeros for single prediction)
    for col in all_base_features:
        input_data[f'{col}_diff1'] = 0
    
    # Create feature vector in correct order
    feature_vector = np.array([
        input_data.get(col, 0) for col in feature_cols
    ])
    
    return feature_vector.reshape(1, -1)

def get_recent_sensor_data(limit: int = 10, id_tools: str = None) -> List[SensorHistory]:
    """Get recent sensor data from Google Sheets with optional id_tools filter"""
    try:
        df = fetch_data_from_sheets(id_tools=id_tools)
        if df is None or len(df) == 0:
            return []
        
        # Ambil data terbaru (limit terakhir)
        recent_data = df.tail(limit)
        
        sensor_history = []
        for index, row in recent_data.iterrows():
            # Jika ada kolom timestamp di sheets, gunakan itu
            # Jika tidak, buat timestamp berdasarkan index
            timestamp = row.get('timestamp', row.get('Date', f"data_{index}"))
            
            sensor_history.append(SensorHistory(
                timestamp=str(timestamp),
                CH4=float(row['CH4']),
                H2S=float(row['H2S']),
                NH3=float(row['NH3']),
                CO2=float(row['CO2'])
            ))
        
        return sensor_history
        
    except Exception as e:
        print(f"Error getting sensor history: {e}")
        return []

def fetch_data_from_sheets(id_tools: str = None):
    """Fetch data from Google Sheets with optional id_tools filter"""
    try:
        response = requests.get(SHEETS_API_URL)
        response.raise_for_status()
        data = response.json()
        
        if 'values' not in data:
            return None
            
        values = data['values']
        if len(values) < 2:  # Need at least header + 1 data row
            return None
            
        # Create DataFrame
        headers = values[0]
        rows = values[1:]
        
        # Filter out empty rows
        rows = [row for row in rows if len(row) >= len(headers) and any(cell.strip() for cell in row)]
        
        if not rows:
            return None
            
        # Pad rows to match header length
        for i, row in enumerate(rows):
            while len(row) < len(headers):
                row.append('')
        
        df = pd.DataFrame(rows, columns=headers)
        
        # Filter by id_tools if provided
        if id_tools is not None and 'ID Tools' in df.columns:
            df = df[df['ID Tools'] == id_tools]
            if len(df) == 0:
                print(f"No data found for id_tools: {id_tools}")
                return None
        
        # Convert numeric columns
        numeric_cols = ['Temperature', 'Humidity', 'CH4', 'NH3', 'CO2', 'H2S', 'pH', 'RED', 'GREEN', 'BLUE']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Remove rows with any NaN values in numeric columns
        df = df.dropna(subset=numeric_cols)
        
        return df
        
    except Exception as e:
        print(f"Error fetching data from sheets: {e}")
        return None

def create_features(df):
    """Create time series features from the dataframe"""
    # Define columns
    target_cols = ['RED', 'GREEN', 'BLUE']
    base_feature_cols = ['Temperature', 'Humidity', 'CH4', 'CO2', 'H2S', 'NH3', 'pH']
    
    # Feature engineering - same as training script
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
    n_lag = 12
    for lag in range(1, n_lag + 1):
        for col in feature_cols + target_cols:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
    
    for col in feature_cols + target_cols:
        df[f'{col}_roll3'] = df[col].rolling(window=3).mean()
        df[f'{col}_roll7'] = df[col].rolling(window=7).mean()
        df[f'{col}_diff1'] = df[col].diff(1)
    
    df = df.dropna().reset_index(drop=True)
    
    # Create final feature column list
    lag_feature_cols = []
    for lag in range(1, n_lag + 1):
        lag_feature_cols += [f'{col}_lag{lag}' for col in feature_cols + target_cols]
    
    roll_feature_cols = [f'{col}_roll3' for col in feature_cols + target_cols] + [f'{col}_roll7' for col in feature_cols + target_cols]
    diff_feature_cols = [f'{col}_diff1' for col in feature_cols + target_cols]
    
    final_feature_cols = feature_cols + lag_feature_cols + roll_feature_cols + diff_feature_cols
    
    return df, final_feature_cols, target_cols

@app.post("/train", response_model=TrainingResponse)
async def train_model():
    """Train the SVR model using data from Google Sheets"""
    try:
        print("Starting model training...")
        
        # Fetch data from Google Sheets
        df = fetch_data_from_sheets()
        if df is None or len(df) < 50:  # Need minimum data for training
            raise HTTPException(
                status_code=400,
                detail="Insufficient data for training. Need at least 50 rows of valid data."
            )
        
        print(f"Fetched {len(df)} rows of data from Google Sheets")
        
        # Create features
        df_processed, final_feature_cols, target_cols = create_features(df)
        
        if len(df_processed) < 20:  # After processing, need minimum data
            raise HTTPException(
                status_code=400,
                detail="Insufficient data after feature engineering. Need more historical data."
            )
        
        print(f"After feature engineering: {len(df_processed)} rows")
        
        # Prepare data
        X = df_processed[final_feature_cols]
        Y = df_processed[target_cols]
        
        # Split data (time order)
        test_size = 0.2
        test_len = int(len(df_processed) * test_size)
        X_train, X_test = X.iloc[:-test_len], X.iloc[-test_len:]
        Y_train, Y_test = Y.iloc[:-test_len], Y.iloc[-test_len:]
        
        # Scaling
        scaler_X = StandardScaler()
        scaler_Y = StandardScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)
        Y_train_scaled = scaler_Y.fit_transform(Y_train)
        Y_test_scaled = scaler_Y.transform(Y_test)
        
        # Model training with GridSearch
        print("Training SVR model...")
        tscv = TimeSeriesSplit(n_splits=3)  # Reduced for faster training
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
            n_jobs=-1
        )
        grid_search.fit(X_train_scaled, Y_train_scaled)
        best_model = grid_search.best_estimator_
        
        # Evaluate model
        Y_pred_scaled = best_model.predict(X_test_scaled)
        Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)
        
        # Calculate metrics
        evaluation_results = {}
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
        
        # Save model and scalers
        joblib.dump(best_model, MODEL_PATH)
        joblib.dump(scaler_X, SCALER_X_PATH)
        joblib.dump(scaler_Y, SCALER_Y_PATH)
        joblib.dump(final_feature_cols, FEATURE_COLS_PATH)
        
        print("Model training completed successfully!")
        
        return TrainingResponse(
            success=True,
            message="Model trained successfully",
            best_params=grid_search.best_params_,
            evaluation=evaluation_results,
            training_data_size=len(df_processed),
            feature_count=len(final_feature_cols),
            timestamp=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in training: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict_rgb(request: PredictRequest) -> FinalStepPredictionResponse:
    """Predict RGB values for single or multiple steps - returns only final result"""
    start_time = time.time()
    timing_info = {}
    print(request)
    sensor_data = request.sensor_data
    id_tools = request.id_tools or sensor_data.id_tools
    n_steps = request.n_steps or 1
    
    try:
        # Check if model exists
        if not all(os.path.exists(path) for path in [MODEL_PATH, SCALER_X_PATH, SCALER_Y_PATH, FEATURE_COLS_PATH]):
            raise HTTPException(
                status_code=400,
                detail="Model not found. Please train the model first."
            )
        
        # Load model and scalers
        load_start = time.time()
        model, scaler_X, scaler_Y, feature_cols = load_cached_model()
        timing_info['model_loading'] = time.time() - load_start
        
        # Get historical data for better predictions
        history_start = time.time()
        sensor_history = get_recent_sensor_data(limit=12, id_tools=id_tools)  # Get more history for lag features
        timing_info['history_loading'] = time.time() - history_start
        
        # Convert sensor history to format needed for prediction
        historical_data = []
        for hist in sensor_history:
            historical_data.append({
                'Temperature': sensor_data.Temperature,  # Use current sensor values
                'Humidity': sensor_data.Humidity,
                'CH4': hist.CH4,
                'NH3': hist.NH3,
                'CO2': hist.CO2,
                'H2S': hist.H2S,
                'pH': sensor_data.pH,
                'RED': 128,  # Default values, will be updated by predictions
                'GREEN': 128,
                'BLUE': 128
            })
        
        # Convert sensor data to dict
        data = sensor_data.dict()
        
        # Multi-step prediction
        prediction_start = time.time()
        predictions = predict_multistep(
            model, scaler_X, scaler_Y, feature_cols, 
            data, n_steps, historical_data
        )
        timing_info['prediction'] = time.time() - prediction_start
        
        # Get final prediction (last step)
        final_prediction = predictions[-1]
        
        # Total timing
        total_time = time.time() - start_time
        timing_info['total'] = total_time
        
        # Print timing info
        print(f"\n🕐 Multi-Step Prediction Timing (n_steps={n_steps}):")
        print(f"  Model loading: {timing_info['model_loading']:.4f}s")
        print(f"  History loading: {timing_info['history_loading']:.4f}s")
        print(f"  Prediction: {timing_info['prediction']:.4f}s")
        print(f"  Total: {timing_info['total']:.4f}s")
        print(f"  Avg per step: {timing_info['prediction']/n_steps:.4f}s")
        
        return FinalStepPredictionResponse(
            success=True,
            prediction=RGBPrediction(
                RED=final_prediction.RED,
                GREEN=final_prediction.GREEN,
                BLUE=final_prediction.BLUE
            ),
            input_data=sensor_data,
            sensor_history=sensor_history,
            n_steps=n_steps,
            final_step_confidence=final_prediction.confidence,
            timestamp=datetime.now().isoformat(),
            timing_info=timing_info
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in multi-step prediction: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

# Update the ID-based endpoint to use same response type
@app.post("/predict/{id_tools}")
async def predict_rgb_by_id(id_tools: str, request_body: dict) -> FinalStepPredictionResponse:
    """Predict RGB values for specific id_tools - returns only final step result"""
    # Extract sensor_data and n_steps from request body
    sensor_data = SensorData(**request_body.get('sensor_data', request_body))
    n_steps = request_body.get('n_steps', 1)
    print(f"n_steps: {n_steps}")
    request = PredictRequest(
        sensor_data=sensor_data, 
        id_tools=id_tools,
        n_steps=n_steps
    )
    
    # Both endpoints now return the same format
    return await predict_rgb(request)

@app.get("/sensor-history")
async def get_sensor_history(
    limit: int = 12, 
    id_tools: Optional[str] = None
) -> SensorHistoryResponse:
    """Get recent sensor history data"""
    start_time = time.time()
    
    try:
        # Get historical data
        sensor_history = get_recent_sensor_data(limit=limit, id_tools=id_tools)
        
        return SensorHistoryResponse(
            success=True,
            sensor_history=sensor_history,
            id_tools=id_tools,
            limit=limit,
            timestamp=datetime.now().isoformat(),
            message=f"Retrieved {len(sensor_history)} sensor history records"
        )
        
    except Exception as e:
        print(f"Error getting sensor history: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sensor-history/{id_tools}")
async def get_sensor_history_by_id(
    id_tools: str,
    limit: int = 10
) -> SensorHistoryResponse:
    """Get recent sensor history data for specific id_tools"""
    
    try:
        # Get historical data for specific id_tools
        sensor_history = get_recent_sensor_data(limit=limit, id_tools=id_tools)
        
        return SensorHistoryResponse(
            success=True,
            sensor_history=sensor_history,
            id_tools=id_tools,
            limit=limit,
            timestamp=datetime.now().isoformat(),
            message=f"Retrieved {len(sensor_history)} sensor history records for {id_tools}"
        )
        
    except Exception as e:
        print(f"Error getting sensor history for {id_tools}: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tools")
async def get_available_tools():
    """Get list of available ID Tools"""
    try:
        df = fetch_data_from_sheets()
        if df is None or 'ID Tools' not in df.columns:
            return {"success": False, "message": "No ID Tools data found"}
        
        unique_tools = df['ID Tools'].unique().tolist()
        return {
            "success": True,
            "tools": unique_tools,
            "count": len(unique_tools)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model/status", response_model=ModelStatus)
async def model_status():
    """Get model status and information"""
    try:
        model_exists = all(os.path.exists(path) for path in [MODEL_PATH, SCALER_X_PATH, SCALER_Y_PATH, FEATURE_COLS_PATH])
        
        status = ModelStatus(
            model_exists=model_exists,
            model_files={
                'model': os.path.exists(MODEL_PATH),
                'scaler_x': os.path.exists(SCALER_X_PATH),
                'scaler_y': os.path.exists(SCALER_Y_PATH),
                'feature_cols': os.path.exists(FEATURE_COLS_PATH)
            }
        )
        
        return status
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        google_sheets_config={
            "spreadsheet_id": SPREADSHEET_ID,
            "sheet_name": SHEET_NAME
        }
    )

def clear_model_cache():
    """Clear the model cache (useful for model updates)"""
    global _cached_model, _cached_scaler_X, _cached_scaler_Y, _cached_feature_cols
    _cached_model = None
    _cached_scaler_X = None
    _cached_scaler_Y = None
    _cached_feature_cols = None
    print("Model cache cleared!")

@app.post("/clear-cache")
async def clear_cache():
    """Clear model cache"""
    clear_model_cache()
    return {"message": "Cache cleared successfully"}

@app.get("/performance-stats")
async def get_performance_stats():
    """Get model performance statistics"""
    return {
        "model_cached": _cached_model is not None,
        "cache_status": "loaded" if _cached_model is not None else "empty",
        "feature_count": len(_cached_feature_cols) if _cached_feature_cols is not None else 0
    }

if __name__ == '__main__':
    import uvicorn
    port = int(os.environ.get('PORT', 5000))
    uvicorn.run(app, host='0.0.0.0', port=port)
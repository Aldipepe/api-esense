from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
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
    id_tools: Optional[str] = None

class PredictRequest(BaseModel):
    sensor_data: SensorData
    id_tools: Optional[str] = None 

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

class EnhancedPredictionResponse(BaseModel):
    success: bool
    prediction: RGBPrediction
    input_data: SensorData
    sensor_history: List[SensorHistory]  # 10 nilai terakhir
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
async def predict_rgb(request: PredictRequest) -> EnhancedPredictionResponse:
    """Predict RGB values and return recent sensor history with timing diagnosis"""
    print("Predict started")
    # Start timing
    start_time = time.time()
    timing_info = {}
    print(f"start time: {start_time}")
    
    sensor_data = request.sensor_data
    id_tools = request.id_tools or sensor_data.id_tools  # Ambil dari request atau sensor_data
    
    try:
        # Check if model exists
        if not all(os.path.exists(path) for path in [MODEL_PATH, SCALER_X_PATH, SCALER_Y_PATH, FEATURE_COLS_PATH]):
            raise HTTPException(
                status_code=400,
                detail="Model not found. Please train the model first."
            )
        
        # Load model and scalers (cached)
        load_start = time.time()
        print(f"load_start: {load_start}")
        model, scaler_X, scaler_Y, feature_cols = load_cached_model()
        timing_info['model_loading'] = time.time() - load_start
        
        # Convert Pydantic model to dict
        data = sensor_data.dict()
        
        # Optimized feature engineering
        feature_start = time.time()
        print(f"feature_start: {feature_start}")
        feature_vector = create_feature_vector_optimized(data, feature_cols)
        timing_info['feature_engineering'] = time.time() - feature_start
        
        # Scale and predict
        prediction_start = time.time()
        print(f"prediction_start: {prediction_start}")
        feature_df = pd.DataFrame(feature_vector, columns=feature_cols)
        feature_vector_scaled = scaler_X.transform(feature_df)
        prediction_scaled = model.predict(feature_vector_scaled)
        prediction = scaler_Y.inverse_transform(prediction_scaled)
        timing_info['prediction'] = time.time() - prediction_start
        
        # Extract RGB values and ensure they're in valid range
        red = max(0, min(255, int(round(prediction[0][0]))))
        green = max(0, min(255, int(round(prediction[0][1]))))
        blue = max(0, min(255, int(round(prediction[0][2]))))
        
        # Get recent sensor history with id_tools filter
        db_start = time.time()
        sensor_history = get_recent_sensor_data(limit=10, id_tools=id_tools)
        timing_info['database_query'] = time.time() - db_start
        
        # Total timing
        total_time = time.time() - start_time
        timing_info['total'] = total_time
        
        # Print timing diagnosis
        print(f"\n🕐 Timing Diagnosis:")
        print(f"  Model loading: {timing_info['model_loading']:.4f}s")
        print(f"  Feature engineering: {timing_info['feature_engineering']:.4f}s")
        print(f"  Prediction: {timing_info['prediction']:.4f}s")
        print(f"  Database query: {timing_info['database_query']:.4f}s")
        print(f"  Total: {timing_info['total']:.4f}s")
        
        # Performance analysis
        if timing_info['total'] > 1.0:
            print("⚠️  Performance Warning: Response time > 1s")
        elif timing_info['total'] > 0.5:
            print("⚡ Performance OK: Response time > 0.5s")
        else:
            print("🚀 Performance Excellent: Response time < 0.5s")
        
        # Identify bottlenecks
        bottleneck = max(timing_info.items(), key=lambda x: x[1] if x[0] != 'total' else 0)
        if bottleneck[0] != 'total':
            print(f"🔍 Bottleneck: {bottleneck[0]} ({bottleneck[1]:.4f}s)")
        
        return {
            "success": True,
            "prediction": {"RED": red, "GREEN": green, "BLUE": blue},
            "input_data": sensor_data.dict(),
            "sensor_history": sensor_history,
            "timestamp": datetime.now().isoformat(),
            "timing_info": timing_info  # Include timing in response (optional)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in prediction: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/{id_tools}")
async def predict_rgb_by_id(id_tools: str, sensor_data: SensorData) -> EnhancedPredictionResponse:
    """Predict RGB values for specific id_tools"""
    request = PredictRequest(sensor_data=sensor_data, id_tools=id_tools)
    return await predict_rgb(request)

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
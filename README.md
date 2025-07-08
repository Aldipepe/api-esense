# ESense API Backend

Backend FastAPI untuk prediksi RGB berdasarkan data sensor menggunakan model SVR (Support Vector Regression).

## Features

- **Training Model**: Endpoint untuk training model SVR menggunakan data dari Google Sheets
- **RGB Prediction**: Endpoint untuk prediksi nilai RGB berdasarkan input sensor
- **Model Status**: Endpoint untuk cek status model yang sudah ditraining
- **Health Check**: Endpoint untuk cek kesehatan API

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Konfigurasi Google Sheets

API ini menggunakan Google Sheets yang sama dengan Flutter app:
- **Spreadsheet ID**: `1bcU9IGJOetAxZVbttzRv-Fa3wE4VEGDyy3HlLPbQHWw`
- **Sheet Name**: `Sheet1`
- **API Key**: `AIzaSyAUm4LRM5eWCLtopXmdDAP8ewuouWtTsvY`

### 3. Format Data di Google Sheets

Pastikan spreadsheet memiliki kolom dengan format berikut:

| Date | Temperature | Humidity | CH4 | NH3 | CO2 | H2S | pH | RED | GREEN | BLUE | ID Tools |
|------|-------------|----------|-----|-----|-----|-----|----|----|-------|------|----------|
| 10/05/2025 23:01:20 | 32.20 | 81.30 | 6.79 | 150.76 | 0.27 | 0.06 | 7.92 | 91 | 0 | 0 | 1 |

## Menjalankan Server

```bash
python main.py
```

atau

```bash
uvicorn main:app --host 0.0.0.0 --port 5000 --reload
```

Server akan berjalan di `http://localhost:5000`

**Dokumentasi Otomatis:**
- **Swagger UI**: `http://localhost:5000/docs` 
- **ReDoc**: `http://localhost:5000/redoc`

## API Endpoints

### 1. Health Check

**GET** `/health`

Mengecek status kesehatan API.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-01-27T10:30:00",
  "google_sheets_config": {
    "spreadsheet_id": "1bcU9IGJOetAxZVbttzRv-Fa3wE4VEGDyy3HlLPbQHWw",
    "sheet_name": "Sheet1"
  }
}
```

### 2. Model Status

**GET** `/model/status`

Mengecek status model yang sudah ditraining.

**Response:**
```json
{
  "model_exists": true,
  "model_files": {
    "model": true,
    "scaler_x": true,
    "scaler_y": true,
    "feature_cols": true
  },
  "model_last_modified": "2025-01-27T10:00:00",
  "scaler_x_last_modified": "2025-01-27T10:00:00"
}
```

### 3. Train Model

**POST** `/train`

Training model SVR menggunakan data dari Google Sheets. Proses ini membutuhkan waktu beberapa menit.

**Response Success:**
```json
{
  "success": true,
  "message": "Model trained successfully",
  "best_params": {
    "estimator__C": 1,
    "estimator__gamma": "scale",
    "estimator__kernel": "rbf"
  },
  "evaluation": {
    "RED": {
      "MAE": 12.34,
      "MSE": 234.56,
      "RMSE": 15.31,
      "R2": 0.85
    },
    "GREEN": {
      "MAE": 10.22,
      "MSE": 180.45,
      "RMSE": 13.43,
      "R2": 0.88
    },
    "BLUE": {
      "MAE": 8.91,
      "MSE": 156.78,
      "RMSE": 12.52,
      "R2": 0.91
    }
  },
  "training_data_size": 150,
  "feature_count": 420,
  "timestamp": "2025-01-27T10:30:00"
}
```

### 4. Predict RGB

**POST** `/predict`

Prediksi nilai RGB berdasarkan input sensor.

**Request Body:**
```json
{
  "Temperature": 32.2,
  "Humidity": 81.3,
  "CH4": 6.79,
  "NH3": 150.76,
  "CO2": 0.27,
  "H2S": 0.06,
  "pH": 7.92
}
```

**Response:**
```json
{
  "success": true,
  "prediction": {
    "RED": 91,
    "GREEN": 5,
    "BLUE": 12
  },
  "input_data": {
    "Temperature": 32.2,
    "Humidity": 81.3,
    "CH4": 6.79,
    "NH3": 150.76,
    "CO2": 0.27,
    "H2S": 0.06,
    "pH": 7.92
  },
  "timestamp": "2025-01-27T10:30:00"
}
```

## Testing

Gunakan script test untuk mencoba semua endpoint:

```bash
python test_api.py
```

Script ini akan:
1. Test health check
2. Cek status model
3. (Opsional) Training model 
4. (Opsional) Test prediksi RGB

## Model Details

- **Algorithm**: Support Vector Regression (SVR) dengan MultiOutputRegressor
- **Features**: 420+ features termasuk lag features, rolling averages, dan feature engineering
- **Targets**: RED, GREEN, BLUE values (0-255)
- **Input**: 7 sensor values (Temperature, Humidity, CH4, NH3, CO2, H2S, pH)

## Troubleshooting

### Error: "Insufficient data for training"
- Pastikan Google Sheets memiliki minimal 50 baris data yang valid
- Cek format kolom sesuai dengan yang diharapkan

### Error: "Model not found"
- Jalankan training terlebih dahulu dengan `POST /train`
- Pastikan training berhasil sebelum melakukan prediksi

### Error: "Missing required fields"
- Pastikan semua field sensor ada dalam request: Temperature, Humidity, CH4, NH3, CO2, H2S, pH

## Manual Training

Selain training melalui API, Anda juga bisa menjalankan training secara manual:

### Menggunakan Script Python

```bash
# Training lengkap dengan hyperparameter tuning
python train_manual.py

# Training cepat tanpa hyperparameter tuning
python train_manual.py --no-hyperparameter-tuning

# Ubah minimum data size
python train_manual.py --min-data-size 100

# Lihat semua opsi
python train_manual.py --help
```

### Menggunakan Batch Script (Windows)

```bash
# Double-click file atau jalankan di command prompt
run_training.bat
```

### Menggunakan Shell Script (Linux/Mac)

```bash
# Berikan permission dan jalankan
chmod +x run_training.sh
./run_training.sh
```

### Output Training Manual

Script manual akan menghasilkan:
- Model files: `trained_svr_model.joblib`, `scaler_x.joblib`, `scaler_y.joblib`, `feature_columns.joblib`
- Training log: `training_log.json` (berisi detail training dan evaluasi)
- Detailed console output dengan emoji dan progress indicators

## Flow Penggunaan

### Opsi 1: Manual Training
1. **Run Training Script**: `python train_manual.py` atau gunakan batch file
2. **Jalankan API Server**: `python main.py`
3. **Test Prediction**: Gunakan endpoint `/predict`

### Opsi 2: API Training
1. **Jalankan API Server**: `python main.py`
2. **Cek Health**: `GET /health`
3. **Cek Model Status**: `GET /model/status` 
4. **Training Model** (jika belum ada): `POST /train`
5. **Prediksi RGB**: `POST /predict` dengan data sensor 
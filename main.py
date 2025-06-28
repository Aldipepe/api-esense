from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import logging
import aiohttp
import os

# Simple logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="E-Sense Monitoring API", version="1.0.0")

# Configuration
GOOGLE_SHEETS_API_KEY = os.getenv("GOOGLE_SHEETS_API_KEY", "AIzaSyAUm4LRM5eWCLtopXmdDAP8ewuouWtTsvY")
SPREADSHEET_ID = "1bcU9IGJOetAxZVbttzRv-Fa3wE4VEGDyy3HlLPbQHWw"
SHEET_NAME = "Sheet1"

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Data models
class SensorData(BaseModel):
    timestamp: str
    temperature: float
    humidity: float
    ch4: float
    nh3: float
    co2: float
    h2s: float
    ph: float
    red: int
    green: int
    blue: int

class WebhookData(BaseModel):
    range: str
    values: list

# Store latest data
latest_sensor_data: SensorData = None

def parse_number(value):
    """Parse number with comma or dot decimal separator"""
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).replace(',', '.'))

def is_valid_row(row):
    """Check if row contains valid sensor data"""
    try:
        if len(row) < 11:
            return False
        
        # Check for "No data" strings
        if any(str(cell) == "No data" for cell in row[1:8]):
            return False
        
        # Try to parse key numeric values
        temp = parse_number(row[1])
        humidity = parse_number(row[2])
        
        # Basic validation
        return temp > 0 and humidity > 0
        
    except (ValueError, IndexError):
        return False

async def fetch_latest_from_sheets():
    """Fetch latest valid data from Google Sheets"""
    global latest_sensor_data
    
    if not GOOGLE_SHEETS_API_KEY:
        logger.warning("No Google Sheets API key provided")
        return
    
    try:
        # Get last 100 rows to search for valid data
        range_name = f"{SHEET_NAME}!A:K"
        url = f"https://sheets.googleapis.com/v4/spreadsheets/{SPREADSHEET_ID}/values/{range_name}"
        
        params = {
            'key': GOOGLE_SHEETS_API_KEY,
            'majorDimension': 'ROWS'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status != 200:
                    logger.error(f"Failed to fetch data: {response.status}")
                    return
                
                data = await response.json()
                values = data.get('values', [])
                
                if len(values) <= 1:  # Only header or no data
                    logger.warning("No data found in spreadsheet")
                    return
                
                # Search from the end for latest valid data
                for i in range(len(values) - 1, 0, -1):
                    row = values[i]
                    
                    if is_valid_row(row):
                        try:
                            latest_sensor_data = SensorData(
                                timestamp=str(row[0]),
                                temperature=parse_number(row[1]),
                                humidity=parse_number(row[2]),
                                ch4=parse_number(row[3]),
                                nh3=parse_number(row[4]),
                                co2=parse_number(row[5]),
                                h2s=parse_number(row[6]),
                                ph=parse_number(row[7]),
                                red=int(parse_number(row[8])),
                                green=int(parse_number(row[9])),
                                blue=int(parse_number(row[10]))
                            )
                        except Exception as e:
                            logger.error(f"Error creating SensorData from row: {row}")
                            logger.error(f"Parsing error: {e}")
                            continue
                        logger.info(f"Latest data updated: {latest_sensor_data.temperature}°C at {latest_sensor_data.timestamp}")
                        return
                
                logger.warning("No valid data found in spreadsheet")
                    
    except Exception as e:
        logger.error(f"Error fetching data: {e}")

@app.on_event("startup")
async def startup_event():
    """Initialize app and fetch initial data"""
    logger.info("Starting E-Sense API...")
    await fetch_latest_from_sheets()

@app.get("/")
async def root():
    return {"message": "E-Sense API is running", "has_data": latest_sensor_data is not None}

@app.get("/api/latest-data", response_model=SensorData)
async def get_latest_data():
    """Get the latest sensor data"""
    try:
        if latest_sensor_data is None:
            logger.warning("No sensor data available - returning 404")
            raise HTTPException(status_code=404, detail="No sensor data available")
        
        # Log data untuk debugging
        logger.info(f"Returning sensor data: temp={latest_sensor_data.temperature}")
        return latest_sensor_data
        
    except HTTPException:
        # Re-raise HTTPException as is
        raise
    except Exception as e:
        logger.error(f"Error in get_latest_data: {e}")
        logger.error(f"Latest sensor data: {latest_sensor_data}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/webhook/sheets")
async def sheets_webhook(data: WebhookData):
    """Process webhook from Google Apps Script"""
    global latest_sensor_data
    
    logger.info("Webhook received from spreadsheet")
    
    try:
        if not data.values:
            raise HTTPException(status_code=400, detail="No data provided")
        
        # Find the latest valid row from webhook data
        valid_row = None
        
        # Search from end to beginning for valid data
        for i in range(len(data.values) - 1, -1, -1):
            row = data.values[i]
            
            if is_valid_row(row):
                valid_row = row
                break
        
        if not valid_row:
            logger.warning("No valid data in webhook")
            raise HTTPException(status_code=400, detail="No valid data found")
        
        # Update latest data
        try:
            latest_sensor_data = SensorData(
                timestamp=str(valid_row[0]),
                temperature=parse_number(valid_row[1]),
                humidity=parse_number(valid_row[2]),
                ch4=parse_number(valid_row[3]),
                nh3=parse_number(valid_row[4]),
                co2=parse_number(valid_row[5]),
                h2s=parse_number(valid_row[6]),
                ph=parse_number(valid_row[7]),
                red=int(parse_number(valid_row[8])),
                green=int(parse_number(valid_row[9])),
                blue=int(parse_number(valid_row[10]))
            )
        except Exception as e:
            logger.error(f"Error creating SensorData from webhook row: {valid_row}")
            logger.error(f"Parsing error: {e}")
            raise HTTPException(status_code=400, detail=f"Invalid data format: {str(e)}")
        
        logger.info(f"Data updated via webhook: {latest_sensor_data.temperature}°C")
        return {"status": "success", "message": "Data updated"}
        
    except Exception as e:
        logger.error(f"Webhook error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/refresh")
async def refresh_data():
    """Manually refresh data from spreadsheet"""
    await fetch_latest_from_sheets()
    if latest_sensor_data:
        return {"status": "success", "data": latest_sensor_data}
    else:
        raise HTTPException(status_code=404, detail="No data found")

@app.get("/api/debug")
async def debug_info():
    """Debug endpoint untuk troubleshooting"""
    try:
        debug_data = {
            "status": "debug",
            "timestamp": datetime.now().isoformat(),
            "has_data": latest_sensor_data is not None,
            "data_type": type(latest_sensor_data).__name__ if latest_sensor_data else "None",
            "last_data_time": latest_sensor_data.timestamp if latest_sensor_data else None,
        }
        
        if latest_sensor_data:
            debug_data.update({
                "temperature": latest_sensor_data.temperature,
                "humidity": latest_sensor_data.humidity,
                "temperature_type": type(latest_sensor_data.temperature).__name__,
                "humidity_type": type(latest_sensor_data.humidity).__name__,
                "raw_data": {
                    "timestamp": latest_sensor_data.timestamp,
                    "temperature": latest_sensor_data.temperature,
                    "humidity": latest_sensor_data.humidity,
                    "ch4": latest_sensor_data.ch4,
                    "nh3": latest_sensor_data.nh3,
                    "co2": latest_sensor_data.co2,
                    "h2s": latest_sensor_data.h2s,
                    "ph": latest_sensor_data.ph,
                    "red": latest_sensor_data.red,
                    "green": latest_sensor_data.green,
                    "blue": latest_sensor_data.blue
                }
            })
        
        return debug_data
        
    except Exception as e:
        return {
            "status": "error", 
            "error": str(e),
            "has_data": latest_sensor_data is not None,
            "data_raw": str(latest_sensor_data) if latest_sensor_data else None
        }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "has_data": latest_sensor_data is not None,
        "last_data_time": latest_sensor_data.timestamp if latest_sensor_data else None
    }

if __name__ == "__main__":
    import uvicorn
    # Host 0.0.0.0 allows access from other devices on same network
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

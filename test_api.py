import requests
import json

# BASE_URL = 'https://api-esense-production.up.railway.app'
BASE_URL = 'https://api-esense-production.up.railway.app'

def test_health_check():
    """Test the health check endpoint"""
    print("=== Testing Health Check ===")
    try:
        response = requests.get(f'{BASE_URL}/health')
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    print()

def test_model_status():
    """Test the model status endpoint"""
    print("=== Testing Model Status ===")
    try:
        response = requests.get(f'{BASE_URL}/model/status')
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    print()

def test_train_model():
    """Test the model training endpoint"""
    print("=== Testing Model Training ===")
    print("This might take a few minutes...")
    try:
        response = requests.post(f'{BASE_URL}/train', timeout=300)  # 5 minutes timeout
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    print()

def test_predict_rgb():
    """Test the RGB prediction endpoint"""
    print("=== Testing RGB Prediction ===")
    
    # Sample sensor data - sesuaikan dengan range yang masuk akal
    sample_data = {
        "Temperature": 32.80,
        "Humidity": 100.00,
        "CH4": 43.74,
        "NH3": 969.92,
        "CO2": 5.10,
        "H2S": 0.98,
        "pH": 10.98,
        "n_steps": 30,
    }
    
    print(f"Input data: {json.dumps(sample_data, indent=2)}")
    
    try:
        response = requests.post(f'{BASE_URL}/predict/2', json=sample_data)
        print(f"Status Code: {response.status_code}")
        print(f"Response Body: {response.text}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
            
            # Extract dan tampilkan RGB secara terpisah untuk clarity
            if result.get('success'):
                rgb = result.get('prediction', {})
                print(f"\n🎨 RGB Prediction:")
                print(f"   RED: {rgb.get('RED', 'N/A')}")
                print(f"   GREEN: {rgb.get('GREEN', 'N/A')}")
                print(f"   BLUE: {rgb.get('BLUE', 'N/A')}")
                
                # Tampilkan sensor history jika ada
                history = result.get('sensor_history', [])
                if history:
                    print(f"\n📊 Recent Sensor History ({len(history)} records):")
                    for i, record in enumerate(history[-3:]):  # Show last 3 records
                        print(f"   {i+1}. CH4: {record.get('CH4')}, CO2: {record.get('CO2')}, H2S: {record.get('H2S')}, NH3: {record.get('NH3')}")
                else:
                    print("\n📊 No sensor history available")
        else:
            print(f"Error Response: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    print()

def test_sensor_history():
    """Test the sensor history endpoint"""
    print("=== Testing Sensor History ===")
    try:
        response = requests.get(f'{BASE_URL}/sensors/history?limit=5')
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            history = response.json()
            print(f"Retrieved {len(history)} sensor records:")
            for i, record in enumerate(history):
                print(f"  {i+1}. Timestamp: {record.get('timestamp')}")
                print(f"     CH4: {record.get('CH4')}, CO2: {record.get('CO2')}")
                print(f"     H2S: {record.get('H2S')}, NH3: {record.get('NH3')}")
                print()
        else:
            print(f"Error Response: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    print()

def test_multiple_predictions():
    """Test multiple predictions with different data"""
    print("=== Testing Multiple Predictions ===")
    
    test_cases = [
        {
            "name": "Normal Conditions",
            "data": {
                "Temperature": 25.0,
                "Humidity": 60.0,
                "CH4": 5.0,
                "NH3": 100.0,
                "CO2": 0.3,
                "H2S": 0.05,
                "pH": 7.0
            }
        },
        {
            "name": "High Temperature",
            "data": {
                "Temperature": 35.0,
                "Humidity": 70.0,
                "CH4": 8.0,
                "NH3": 200.0,
                "CO2": 0.5,
                "H2S": 0.1,
                "pH": 7.5
            }
        },
        {
            "name": "Low pH",
            "data": {
                "Temperature": 20.0,
                "Humidity": 40.0,
                "CH4": 3.0,
                "NH3": 50.0,
                "CO2": 0.2,
                "H2S": 0.02,
                "pH": 6.0
            }
        }
    ]
    
    for test_case in test_cases:
        print(f"--- {test_case['name']} ---")
        try:
            response = requests.post(f'{BASE_URL}/predict', json=test_case['data'])
            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    rgb = result.get('prediction', {})
                    print(f"RGB: R={rgb.get('RED')}, G={rgb.get('GREEN')}, B={rgb.get('BLUE')}")
                else:
                    print(f"Prediction failed: {result}")
            else:
                print(f"Error {response.status_code}: {response.text}")
        except requests.exceptions.RequestException as e:
            print(f"Error: {e}")
        print()

if __name__ == '__main__':
    print("🚀 FastAPI Test Script")
    print(f"Make sure the FastAPI server is running on {BASE_URL}")
    print("=" * 60)
    

    # Test basic endpoints
    # test_health_check()
    # test_model_status()
    # test_train_model()
    test_predict_rgb()
    # Ask user if they want to train the model
    # train_choice = input("Do you want to train the model? This requires data in Google Sheets (y/n): ").lower()
    # if train_choice == 'y':
    #     test_train_model()
    #     test_model_status()  # Check status after training
    
    # # Test sensor history
    # history_choice = input("Do you want to test sensor history endpoint? (y/n): ").lower()
    # if history_choice == 'y':
    #     test_sensor_history()
    
    # # Test prediction
    # predict_choice = input("Do you want to test single prediction? (y/n): ").lower()
    # if predict_choice == 'y':
    #     test_predict_rgb()
    
    # # Test multiple predictions
    # multiple_choice = input("Do you want to test multiple predictions? (y/n): ").lower()
    # if multiple_choice == 'y':
    #     test_multiple_predictions()
    
    print("🎉 Testing completed!")
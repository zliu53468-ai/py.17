from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import xgboost as xgb
import json
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)  # 允許前端跨域請求

# 全域變數儲存模型
models = {}
prediction_cache = {}

# 載入所有模型
def load_models():
    try:
        # 載入XGBoost模型
        models['xgb'] = xgb.Booster()
        models['xgb'].load_model('models/xgboost_model.json')
        
        # 載入隨機森林模型
        with open('models/random_forest.pkl', 'rb') as f:
            models['rf'] = pickle.load(f)
            
        # 載入LSTM模型
        models['lstm'] = load_model('models/lstm_model.h5')
        
        # 載入CNN模型
        models['cnn'] = load_model('models/cnn_model.h5')
        
        print("所有模型載入完成")
    except Exception as e:
        print(f"模型載入錯誤: {str(e)}")

# 處理不同模型的輸入格式
def prepare_input_data(history, model_type):
    # 將歷史資料轉換為模型可接受的格式
    history = history[-100:]  # 只使用最近100條記錄
    
    if model_type == 'xgb':
        # XGBoost特徵工程
        features = extract_features(history)
        return xgb.DMatrix(np.array([features]))
    
    elif model_type == 'rf':
        features = extract_features(history)
        return np.array([features])
    
    elif model_type == 'lstm':
        # 轉換為LSTM需要的3D格式 [samples, timesteps, features]
        seq = sequence_to_lstm_input(history, time_steps=10)
        return seq.reshape(1, seq.shape[0], seq.shape[1])
    
    elif model_type == 'cnn':
        # 轉換為CNN需要的3D格式
        seq = sequence_to_cnn_input(history, length=20)
        return seq.reshape(1, seq.shape[0], seq.shape[1], 1)
    
    return None

# 特徵提取函數
def extract_features(history):
    # 實現你的特徵提取邏輯
    # 這裡只是一個示例
    b_count = history.count('B')
    p_count = history.count('P')
    t_count = history.count('T')
    
    # 計算各種統計特徵
    features = [
        b_count / len(history) if len(history) > 0 else 0,
        p_count / len(history) if len(history) > 0 else 0,
        t_count / len(history) if len(history) > 0 else 0,
        # 可以添加更多特徵...
    ]
    return features

# API路由 - 獲取預測
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        history = data.get('history', [])
        model_type = data.get('model_type', 'xgb')
        
        # 檢查快取
        cache_key = f"{model_type}_{'_'.join(history[-10:])}"
        if cache_key in prediction_cache:
            cached = prediction_cache[cache_key]
            if datetime.now() < cached['expiry']:
                return jsonify(cached['prediction'])
        
        # 準備輸入數據
        input_data = prepare_input_data(history, model_type)
        
        # 根據模型類型進行預測
        if model_type == 'xgb' and 'xgb' in models:
            prediction = models['xgb'].predict(input_data)
            result = process_xgb_prediction(prediction)
        
        elif model_type == 'rf' and 'rf' in models:
            prediction = models['rf'].predict_proba(input_data)
            result = process_rf_prediction(prediction)
        
        elif model_type == 'lstm' and 'lstm' in models:
            prediction = models['lstm'].predict(input_data)
            result = process_lstm_prediction(prediction)
        
        elif model_type == 'cnn' and 'cnn' in models:
            prediction = models['cnn'].predict(input_data)
            result = process_cnn_prediction(prediction)
        
        else:
            return jsonify({'error': '模型未找到或未載入'})
        
        # 儲存到快取 (5分鐘過期)
        prediction_cache[cache_key] = {
            'prediction': result,
            'expiry': datetime.now() + timedelta(minutes=5)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)})

# 其他輔助函數和路由...
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'models_loaded': list(models.keys())})

if __name__ == '__main__':
    load_models()
    app.run(host='0.0.0.0', port=5000)
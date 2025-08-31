from flask import Flask, request, jsonify
from joblib import load
import pandas as pd
from src.preprocess import preprocess_data
from src import config

app = Flask(__name__)

# Cargar modelo al iniciar
model = load(config.MODEL_PATH)
columns = load(config.COLUMNS_PATH)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        df = pd.DataFrame([data])
        df_processed = preprocess_data(df)
        
        # Asegurar mismas columnas
        for col in columns:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[columns]
        
        prediction = model.predict(df_processed)[0]
        
        return jsonify({
            'predicted_price': float(prediction),
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
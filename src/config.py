import os

# Obtener la ruta base del proyecto (directorio padre de src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Rutas absolutas
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "kc_house_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
INPUT_PATH = os.path.join(BASE_DIR, "data", "test_input.csv")
COLUMNS_PATH = os.path.join(BASE_DIR, "models", "model_columns.pkl")

# Crear directorios si no existen
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)

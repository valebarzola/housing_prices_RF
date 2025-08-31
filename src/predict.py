from joblib import load
import pandas as pd
from src.preprocess import preprocess_data

def load_model(path):
    return load(path)

def make_prediction(model,input_data):
    return model.predict(input_data)

def predict_from_file(model,input_csv_path,columns_path):
    df_new= pd.read_csv(input_csv_path)
    df_processed = preprocess_data(df_new)

    trained_columns = load(columns_path)
   
    for column in trained_columns:
        if column not in df_processed.columns:
            df_processed[column] = 0
    df_processed = df_processed[trained_columns]

    predictions = model.predict(df_processed)

    return predictions
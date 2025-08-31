import pandas as pd
from src.feature_engineering import create_advanced_features

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    print("Initial data shape:", df.shape)
    df = df.drop(columns=["id"], errors='ignore')

    # Drop columns with more than 40% missing values && axis=1 is for columns, 0 means rows
    df = df.dropna(thresh=len(df)*0.6, axis=1) 

    df= df.fillna(df.mean(numeric_only=True))  # Fill NaN with column means for numeric columns

    df = create_advanced_features(df)
    df = df.drop(columns=["date"], errors='ignore')  # Drop date column if it exists
    df = df.drop(columns=["zipcode"], errors='ignore')  # Drop zipcode column if it exists

    df = pd.get_dummies(df, drop_first=True)  # Convert categorical variables to dummy variables

    print("Preprocessing complete. Data shape:", df.shape)

    return df


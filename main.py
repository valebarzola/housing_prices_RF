from src import config
from src.preprocess import preprocess_data, load_data
from src.train_model import train_and_save_model
from src.evaluate import evaluate_model

def main():
    df = load_data(config.RAW_DATA_PATH)
    df_clean = preprocess_data(df)

    X = df_clean.drop(columns=["price"])
    y = df_clean["price"]
    model, x_test, y_test = train_and_save_model(X, y, config.MODEL_PATH)
    evaluate_model(model, x_test, y_test)

if __name__ == "__main__":
    main()

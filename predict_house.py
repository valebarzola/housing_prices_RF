from src import config
from src.predict import load_model,predict_from_file

def main():
    model=load_model(config.MODEL_PATH)
    predictions=predict_from_file(model,config.INPUT_PATH,config.COLUMNS_PATH)

    for i, price in enumerate(predictions):
        print(f"Prediction for house {i+1}: ${price:,.2f}")

if __name__ == "__main__":
    main()

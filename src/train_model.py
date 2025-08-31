from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from joblib import dump
from src import config

def train_and_save_model(x,y,model_path):
    x_train,x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100,random_state=42)
    model.fit(x_train, y_train)
    dump(model, model_path)

    dump(x.columns.tolist(),config.COLUMNS_PATH)

    return model, x_test, y_test
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib
import numpy as np


class HousePriceModel:

    def __init__(self):
        self.linear_model = LinearRegression()
        self.rf_model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )
    def train_models(self, X_train, y_train):
        self.linear_model.fit(X_train, y_train)
        self.rf_model.fit(X_train, y_train)

    def evaluate_model(self, model, X_test, y_test):
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        return predictions, mae, rmse, r2

    def save_model(self, model, path):
        joblib.dump(model, path)
        print(f'Model saved at {path}')       
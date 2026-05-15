import joblib
import pandas as pd


class Predictor:

    def __init__(self, model_path):
        self.model = joblib.load(model_path)

    def predict_price(self, input_data):
        df = pd.DataFrame([input_data])
        prediction = self.model.predict(df)
        return prediction[0]
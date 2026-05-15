from src.prediction import Predictor

predictor = Predictor(
    'models/house_price_model.pkl'
)

sample_house = {
    'GrLivArea': 2000,
    'BedroomAbvGr': 3,
    'FullBath': 2,
    'GarageCars': 2,
    'TotalBsmtSF': 1000,
    'OverallQual': 7,
    'YearBuilt': 2005,
    'Neighborhood': 5
}

predicted_price = predictor.predict_price(
    sample_house
)

print('Predicted House Price:', predicted_price)
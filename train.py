from src.data_preprocessing import (
    load_data,
    preprocess_data
)

from src.model_training import HousePriceModel

from src.visualization import (
    correlation_heatmap,
    actual_vs_predicted,
    feature_importance
)
import os
from pathlib import Path


# Get absolute paths relative to this script
PROJECT_ROOT = Path(__file__).parent
os.makedirs(PROJECT_ROOT / 'models', exist_ok=True)
os.makedirs(PROJECT_ROOT / 'outputs', exist_ok=True)

print('Loading dataset...')

df = load_data(str(PROJECT_ROOT / 'data' / 'housing.csv'))

print(df.head())

print('\nPreprocessing data...')

(
    X_train,
    X_test,
    y_train,
    y_test,
    le_neighborhood
) = preprocess_data(df)

print('\nGenerating EDA visualizations...')
correlation_heatmap(df)

print('\nTraining models...')

trainer = HousePriceModel()
trainer.train_models(X_train, y_train)

print('\nEvaluating Linear Regression...')

(
    lr_predictions,
    lr_mae,
    lr_rmse,
    lr_r2
) = trainer.evaluate_model(
    trainer.linear_model,
    X_test,
    y_test
)

print('Linear Regression Results')
print('MAE:', lr_mae)
print('RMSE:', lr_rmse)
print('R2 Score:', lr_r2)

print('\nEvaluating Random Forest...')

(
    rf_predictions,
    rf_mae,
    rf_rmse,
    rf_r2
) = trainer.evaluate_model(
    trainer.rf_model,
    X_test,
    y_test
)

print('Random Forest Results')
print('MAE:', rf_mae)
print('RMSE:', rf_rmse)
print('R2 Score:', rf_r2)

actual_vs_predicted(y_test, rf_predictions)
feature_importance(trainer.rf_model, X_train.columns)

trainer.save_model(
    trainer.rf_model,
    str(PROJECT_ROOT / 'models' / 'house_price_model.pkl')
)

print('\nProject completed successfully')
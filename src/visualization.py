import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def correlation_heatmap(df):
    plt.figure(figsize=(10, 7))
    sns.heatmap(df.corr(numeric_only=True), annot=True)
    plt.title('Correlation Heatmap')
    plt.savefig('outputs/correlation_heatmap.png')
    plt.close()
def actual_vs_predicted(y_test, predictions):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions)
    plt.xlabel('Actual Prices')
    plt.ylabel('Predicted Prices')
    plt.title('Actual vs Predicted Prices')
    plt.savefig('outputs/actual_vs_predicted.png')
    plt.close()
def feature_importance(model, X_columns):
    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        'Feature': X_columns,
        'Importance': importance
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        x='Importance',
        y='Feature',
        data=importance_df
    )

    plt.title('Feature Importance')
    plt.savefig('outputs/feature_importance.png')
    plt.close()
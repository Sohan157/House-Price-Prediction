import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):

    df = df.copy()

    # Select useful columns
    selected_columns = [
        'GrLivArea',
        'BedroomAbvGr',
        'FullBath',
        'GarageCars',
        'TotalBsmtSF',
        'OverallQual',
        'YearBuilt',
        'Neighborhood',
        'SalePrice'
    ]

    df = df[selected_columns]

    # Handle missing values
    df = df.dropna()

    # Encode categorical column
    le_neighborhood = LabelEncoder()

    df['Neighborhood'] = le_neighborhood.fit_transform(
        df['Neighborhood']
    )

    # Features and target
    X = df.drop('SalePrice', axis=1)
    y = df['SalePrice']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        le_neighborhood
    )
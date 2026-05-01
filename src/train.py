from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib

def train_model(data, model=None):

    #print("Available columns:", data.columns.tolist())

    # ✅ Safe Feature Engineering
    if 'GrLivArea' in data.columns and 'TotalBsmtSF' in data.columns:
        data['TotalArea'] = data['GrLivArea'] + data['TotalBsmtSF']

    if 'YearBuilt' in data.columns:
        data['HouseAge'] = 2026 - data['YearBuilt']

    # ✅ Feature list
    features = [
        'GrLivArea', 'BedroomAbvGr', 'FullBath',
        'OverallQual', 'GarageCars',
        'TotalBsmtSF', 'YearBuilt',
        'TotalArea', 'HouseAge'
    ]

    # ✅ Keep only existing columns
    features = [col for col in features if col in data.columns]

    print("Using features:", features)

    x = data[features]
    y = data['SalePrice']

    # ✅ Handle missing values
    x = x.fillna(x.mean(numeric_only=True))

    # ✅ Split
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    # ✅ Model
    model = RandomForestRegressor(n_estimators=200, random_state=42)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print('MSE:', mean_squared_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

    joblib.dump(model, 'outputs/model.pkl')
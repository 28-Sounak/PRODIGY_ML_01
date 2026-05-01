import joblib

def predict(input_data):
    model = joblib.load('outputs/model.pkl')
    prediction = model.predict([input_data])
    return prediction
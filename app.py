from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

model = joblib.load('outputs/model.pkl')

@app.route('/')

def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])

def predict():
    try:
        features = [
            float(request.form['GrLivArea']),
            float(request.form['BedroomAbvGr']),
            float(request.form['FullBath']),
            float(request.form['OverallQual']),
            float(request.form['GarageCars']),
            float(request.form['TotalBsmtSF']),
            float(request.form['YearBuilt']),
        ]

        total_area = features[0] + features[5]

        house_age = 2026 - features[6]

        final_features = np.array([features + [total_area, house_age]])

        prediction = model.predict(final_features)[0]

        return render_template('index.html', prediction_text=f"Predicted Price: {int(prediction)}")
    
    except Exception as e:
        return str(e)
    
if __name__ == "__main__":
    app.run(debug=True)
        
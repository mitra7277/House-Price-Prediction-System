import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "house_price_model.pkl")

model = joblib.load(MODEL_PATH)

sample = pd.DataFrame({
    "OverallQual": [7],
    "GrLivArea": [1800],
    "GarageCars": [2],
    "GarageArea": [500],
    "TotalBsmtSF": [900],
    "FullBath": [2],
    "YearBuilt": [2005]
})

prediction = model.predict(sample)

print(f"Predicted House Price: ${prediction[0]:,.2f}")
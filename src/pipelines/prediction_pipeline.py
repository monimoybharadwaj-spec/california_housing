import sys
import os
import pandas as pd

from src.logging.logger import logging
from src.exception.exception import CustomException
from src.utils.utils import load_model, MODEL_PATH

SCALER_PATH = "artifacts/preprocessors/scaler.pkl"

class PredictionPipeline:

    def __init__(self):
        self.model_path = MODEL_PATH
        self.scaler = load_model(SCALER_PATH)
        self.model = load_model(MODEL_PATH)

        logging.info(f"Saved model loaded successfully from {MODEL_PATH}")
        logging.info(f"Saved scaler loaded successfully from {SCALER_PATH}")

    def predict(self, input_data):

        try:
            logging.info("Generating prediction.")

            input_df = pd.DataFrame([input_data])

            num_cols = [
            "longitude",
            "latitude",
            "housing_median_age",
            "total_rooms",
            "total_bedrooms",
            "population",
            "households",
            "median_income",
            "rooms_per_house",
            "bedrooms_per_room"
            ]

            input_df[num_cols] = self.scaler.transform(input_df[num_cols])
    
            prediction = self.model.predict(input_df)

            logging.info(f"Prediction : {prediction[0]}")
            return prediction[0]
        
        except Exception as e:
            raise CustomException(e, sys)
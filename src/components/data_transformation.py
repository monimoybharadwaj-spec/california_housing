import os
import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.logging.logger import logging
from src.exception.exception import CustomException
from src.utils.utils import save_model

@dataclass
class DataTransformationConfig:
    processed_data_path = "artifacts/processed_data_from_pipeline/processed_housing.csv"
    scaler_path = "artifacts/preprocessors/scaler.pkl"

class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def initiate_data_transformation(self, df):
        logging.info("Data transformation initialized.")

        try:
            # Missing value treatment
            logging.info("Applying median imputation using SimpleImputer...")

            imputer = SimpleImputer(strategy = 'median')
            df["total_bedrooms"] = imputer.fit_transform(df[["total_bedrooms"]])

            # Feature Engineering
            logging.info("Creating new features using existing features...")

            df["rooms_per_house"] = df["total_rooms"] / df["households"]
            df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]

            # One-hot encoding
            logging.info("One-hot encoding of categorical features...")

            encoder = OneHotEncoder(handle_unknown = "ignore", sparse_output = False)
            encoded = encoder.fit_transform(df[["ocean_proximity"]])
            encoded_df = pd.DataFrame(encoded, columns = encoder.get_feature_names_out(["ocean_proximity"]), index = df.index)
            df = pd.concat([df, encoded_df], axis = 1)
            df = df.drop("ocean_proximity", axis = 1)

            # Fixing the feature names (removing < and whitespaces)
            logging.info("Fixing the column names by removing special characters...")

            df.columns = df.columns.str.replace("<", "less_than_", regex = False)
            df.columns = df.columns.str.replace(" ", "_", regex = False)

            # Feature scaling
            logging.info("Scaling numerical features using Standard Scaler...")

            num_cols = ['longitude', 
            'latitude', 
            'housing_median_age', 
            'total_rooms',
            'total_bedrooms', 
            'population', 
            'households', 
            'median_income',
            'rooms_per_house', 
            'bedrooms_per_room'
            ]
            scaler = StandardScaler()
            df[num_cols] = scaler.fit_transform(df[num_cols])

            # Saving the scaler.pkl for prediction
            logging.info(f"Saving the scaler.pkl file for prediction at {self.data_transformation_config.scaler_path}")
            
            save_model(scaler, self.data_transformation_config.scaler_path)

            # Saving processed CSV file
            logging.info("Saving the processed CSV file...")

            dir_path = os.path.dirname(self.data_transformation_config.processed_data_path)
            os.makedirs(dir_path, exist_ok = True)

            df.to_csv(self.data_transformation_config.processed_data_path, index = False)
            logging.info(f"Processed CSV file saved to {self.data_transformation_config.processed_data_path}")
            logging.info("Data transformation completed successfully.")
            return df
        
        except Exception as e:
            raise CustomException(e, sys)
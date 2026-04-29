import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass

from src.logging.logger import logging
from src.exception.exception import CustomException

@dataclass
class DataIngestionConfig:
    raw_data_path = "artifacts/raw_data/housing.csv"

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data Ingestion Initiated.")

        try:
            df = pd.read_csv(self.ingestion_config.raw_data_path)
            logging.info(f"Dataset loaded succesfully from {self.ingestion_config.raw_data_path}.")
            return df
        
        except Exception as e:
            raise CustomException(e, sys)
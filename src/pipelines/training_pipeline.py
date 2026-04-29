import sys

from src.logging.logger import logging
from src.exception.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class ModelTrainingPipeline:

    def __init__(self):
        pass

    def run_training_pipeline(self):
        logging.info("Training pipeline initialized...")

        try:
            # Data Ingestion
            ingestion = DataIngestion()
            df = ingestion.initiate_data_ingestion()

            # Data Transformation
            transformation = DataTransformation()
            df = transformation.initiate_data_transformation(df)

            # Model Training
            trainer = ModelTrainer()
            trainer.initiate_model_training(df)

            logging.info("Model training pipeline completed successfully.")

        except Exception as e:
            raise CustomException(e, sys)
        
if __name__ == "__main__":
    pipeline = ModelTrainingPipeline()
    pipeline.run_training_pipeline()
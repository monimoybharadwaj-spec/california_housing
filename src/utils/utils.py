import os
import sys
import joblib
import numpy as np

from src.exception.exception import CustomException

MODEL_PATH = "artifacts/trained_model/final_model.pkl"

def save_model(model, model_path = MODEL_PATH):
    
    try:
        dir_path = os.path.dirname(model_path)
        os.makedirs(dir_path, exist_ok = True)
        joblib.dump(model, model_path)
    
    except Exception as e:
        raise CustomException(e, sys)
    
def load_model(model_path = MODEL_PATH):

    try:
        return joblib.load(model_path)
    
    except Exception as e:
        raise CustomException(e, sys)
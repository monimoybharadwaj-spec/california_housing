import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from src.logging.logger import logging
from src.exception.exception import CustomException
from src.utils.utils import save_model

@dataclass
class ModelTrainerConfig:
    trained_model_path = "artifacts/trained_model/final_model.pkl"
    model_results_path = "artifacts/model_comparison_results/model_comparison.csv"

class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_training(self, df):
        logging.info("Model training initialized.")

        try:
            # Spearate target and variables
            logging.info("Separating target and variables")

            X = df.drop("median_house_value", axis = 1)
            y = df['median_house_value']

            # Train-test split
            logging.info("Performing train test split.")

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size = 0.2, random_state = 1
            )

            # Model comparison
            logging.info("Comparing various regression models.")
            
            results = []
            models = {
                "Linear Regressor" : LinearRegression(),
                "Ridge" : Ridge(),
                "Lasso" : Lasso(),
                "Decision Trees Regressor" : DecisionTreeRegressor(random_state = 1),
                "Random Forest Regressor" : RandomForestRegressor(random_state = 1),
                "Gradient Boosting Regressor" : GradientBoostingRegressor(random_state = 1),
                "K Nearest Neighbours Regressor" : KNeighborsRegressor(),
                "XG Boost" : XGBRegressor() 
            }
            for name, model in models.items():
                logging.info(f"Training model : {name}")

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)

                results.append([name, mse, rmse, mae, r2])

            results_df = pd.DataFrame(results, columns = [
                "Model", "MSE", "RMSE", "MAE", "R2 score"
            ])
            results_df = results_df.sort_values(by = "R2 score", ascending = False)
            logging.info(f"Performance of various regression models : {results_df}")

            # Creating results comparison directory
            dir_path = os.path.dirname(self.model_trainer_config.model_results_path)
            os.makedirs(dir_path, exist_ok = True)

            results_df.to_csv(self.model_trainer_config.model_results_path, index = False)
            logging.info(f"Model comparison results saved to {self.model_trainer_config.model_results_path}")

            # Final model 
            logging.info("Selecting Random Forest Regressor as the final model.")

            rfr = RandomForestRegressor(random_state = 1)

            # Hyperparameter tuning of the final model
            logging.info("Hyperparameter tuning of the final model using GridSearchCV.")

            param_grid = {
                "n_estimators" : [100, 200, 300],
                "max_depth" : [None, 10, 15, 20],
                "min_samples_split" : [2, 5, 10], 
                "min_samples_leaf" : [1, 2, 4] 
            }

            grid = GridSearchCV(
                estimator = rfr, param_grid = param_grid, cv = 5, scoring = "neg_mean_squared_error", n_jobs = -1
            )
            grid.fit(X_train, y_train)

            best_model = grid.best_estimator_
            logging.info(
                f"Best model is {best_model}"
                f"Best parameters are {grid.best_params_}"
                f"Best score is {grid.best_score_}")
            
            # Evaluation of final model / best model
            pred = best_model.predict(X_test)

            mse = mean_squared_error(y_test, pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, pred)
            r2 = r2_score(y_test, pred)

            logging.info(
                f"MSE : {mse} "
                f"RMSE : {rmse} "
                f"MAE : {mae} "
                f"r2 score : {r2}"
            )

            # Save the best model
            save_model(best_model, self.model_trainer_config.trained_model_path)
            logging.info(f"Best model saved at {self.model_trainer_config.trained_model_path}")
            return best_model
        
        except Exception as e:
            raise CustomException(e, sys)
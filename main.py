from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from lib.preprocess import Preprocess
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from lib.plotter import Plotter
from lib.logger import Logger
from itertools import product
import pandas as pd
import gc

csv_path = "dataset/student_failure/train.csv"
target = 'score_examen'

missing_strategies = ['remove', 'impute', 'impute_with_flag']
categorical_strategies = ['drop', 'ordinal', 'one_hot']
model_types = ["RandomForestRegressor", "XGBoost", "LightGBM", "CatBoost"]

class Strategy:

    def __init__(self, model="RandomForestRegressor", missing_strategy=None, categorical_strategy=None):
        self.model = model
        self.missing_strategy = missing_strategy
        self.categorical_strategy = categorical_strategy
        
        self.mae = None
        self.rmse = None
        self.trained_model = None
        self.metrics = {}
        
        self.configs = {
            'missing_strategy': missing_strategy,
            'categorical_strategy': categorical_strategy,
            'model': model
        }
        
        self.name = f"{self.model}_missing_{missing_strategy}_categorical_{categorical_strategy}"

    def __str__(self):
        desc = "\n" + "="*80
        desc += f"\nStrategy(model='{self.model}', missing='{self.missing_strategy}', categorical='{self.categorical_strategy}') => mae = {self.mae}\n"
        desc += "="*80
        return desc

    def header(self):
        header = "\n" + "="*80 + "\n"
        header += f"Model: {self.model} | Missing: {self.missing_strategy} | Categorical: {self.categorical_strategy}\n"
        header += "="*80
        return header

    def apply(self, df):
        if self.missing_strategy == 'remove':
            df = Preprocess.remove_missing_data(df)
        elif self.missing_strategy == 'impute':
            df = Preprocess.impute_missing_data(df)
        elif self.missing_strategy == 'impute_with_flag':
            df = Preprocess.extension_to_impute_missing_data(df)

        categorical_cols = Preprocess().identify_categorical_variables(df)['categorical']
        
        if self.categorical_strategy == 'drop':
            df = Preprocess.drop_categorical_variables(df, categorical_cols)
        elif self.categorical_strategy == 'ordinal':
            df = Preprocess.ordinal_encode_categorical_variables(df, categorical_cols)
        elif self.categorical_strategy == 'one_hot':
            df = Preprocess.one_hot_encode_categorical_variables(df, categorical_cols)

        return df

    def train_and_evaluate(self, df, mi_threshold=0.01):
        self.processed_df = self.apply(df)
        mutual_informations = Preprocess.compute_mutual_information(self.processed_df, target_col=target)
        Logger.info("\nMutual Information Scores:")
        for feature, score in mutual_informations.items():
            # If the mutual information score is below the threshold, we can consider dropping the feature
            if score <= mi_threshold:
                self.processed_df.drop(columns=[feature], inplace=True)
                continue
            Logger.info(f"  {feature}: {score:.4f}")


        train_df, val_df = Preprocess.split_for_validation(self.processed_df)
        if self.model == "RandomForestRegressor":
            # n_jobs=-1 pour utiliser tous les cœurs disponibles et accélérer l'entraînement
            self.trained_model = RandomForestRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(train_df.drop(columns=[target]), train_df[target])

        elif self.model == "XGBoost":
            self.trained_model = XGBRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(train_df.drop(columns=[target]), train_df[target])

        elif self.model == "LightGBM":
            self.trained_model = LGBMRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(train_df.drop(columns=[target]), train_df[target])

        elif self.model == "CatBoost":
            self.trained_model = CatBoostRegressor(random_state=42, n_estimators=100, verbose=0)
            self.trained_model.fit(train_df.drop(columns=[target]), train_df[target])

        predictions = self.trained_model.predict(val_df.drop(columns=[target]))
        self.mae = mean_absolute_error(val_df[target], predictions)
        self.rmse = mean_squared_error(val_df[target], predictions)
        Logger.info(f"\nMean Absolute Error: {self.mae:.4f}")
        Logger.info(f"Root Mean Squared Error: {self.rmse:.4f}")
        self.metrics['mae'] = self.mae  # Store MAE in metrics for logging
        self.metrics['rmse'] = self.rmse  # Store RMSE in metrics for logging


og_dataset = pd.read_csv(csv_path)
Preprocess.display_dataset_infos(og_dataset)

all_strategies = [Strategy(model, missing, categorical) for model, missing, categorical in product(model_types, missing_strategies, categorical_strategies)]
Logger.add_description("Entrainement de plusieurs type de modèles avec différentes stratégies de gestions de données.\nIl s'occupe ici essentiellement des données manquantes et des variables categorielles.\nLes performances sont évaluées avec le MAE sur un jeu de validation.\nOn test toutes les combinaisons possibles entre les stratégies de gestion des données manquantes et des variables catégorielles.\n Ces stratégies sont: \n- Missing: remove, impute, impute_with_flag\n- Categorical: drop, ordinal, one_hot")

mae = []
rmse = []

i = 0
for strategy in all_strategies:
    Logger.info("Training number: " + str(i))
    Logger.info(f"  {i}/{len(all_strategies)} ({i/len(all_strategies)*100:.2f}%) completed")
    Logger.info(strategy.header())
    strategy.train_and_evaluate(og_dataset.copy())
    Logger.info(strategy)
    Logger.save_model(strategy)

    mae.append(strategy.mae)
    rmse.append(strategy.rmse)
    
    Plotter.prediction_error_plot(strategy.trained_model.predict(strategy.processed_df.drop(columns=[target])), strategy.processed_df[target], strategy.name, show=False, save_path=f"results/{strategy.name}/prediction_error_plot.png")
    Plotter.residuals_plot(strategy.trained_model.predict(strategy.processed_df.drop(columns=[target])), strategy.processed_df[target], strategy.name, show=False, save_path=f"results/{strategy.name}/residuals_plot.png")
    Plotter.RMSE_plot(strategy.trained_model.predict(strategy.processed_df.drop(columns=[target])), strategy.processed_df[target], strategy.name, show=False, save_path=f"results/{strategy.name}/RMSE_plot.png")
    Plotter.feature_importance_plot(strategy.trained_model, strategy.processed_df.drop(columns=[target]).columns, strategy.name, show=False, save_path=f"results/{strategy.name}/feature_importance_plot.png")
    Plotter.partial_dependence_plot(strategy.trained_model, strategy.processed_df.drop(columns=[target]), feature=strategy.processed_df.drop(columns=[target]).columns[0], strategy_name=strategy.name, show=False, save_path=f"results/{strategy.name}/partial_dependence_plot.png")

    i += 1
    strategy.trained_model = None # Free the now saved model from memory
    strategy.processed_df = None # Free the processed dataframe from memory
    gc.collect() # Force garbage collection

Plotter.comparison_plot(all_strategies, metric='mae', show=False, save_path="results/mae_comparison_plot.png")
Plotter.comparison_plot(all_strategies, metric='rmse', show=False, save_path="results/rmse_comparison_plot.png")

Logger.info(f"Min MAE achieved: {min(mae):.4f} => Strategy: {all_strategies[mae.index(min(mae))].name}")
Logger.info(f"Min RMSE achieved: {min(rmse):.4f} => Strategy: {all_strategies[rmse.index(min(rmse))].name}")
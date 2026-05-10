from sklearn.metrics import mean_absolute_error, mean_squared_error
from .feature_handler import FeatureSelection, FeatureEngineer
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from .preprocess import Preprocess
from xgboost import XGBRegressor
from itertools import product
from .logger import Logger
import pandas as pd

class Strategy:

    def __init__(self, target, model="RandomForestRegressor", missing_strategy=None, categorical_strategy=None, feature_engineering=False, new_feature=None):
        self.target = target
        self.model = model
        self.missing_strategy = missing_strategy
        self.categorical_strategy = categorical_strategy
        self.feature_engineering = feature_engineering
        self.new_feature = new_feature

        self.mae = None
        self.rmse = None
        self.trained_model = None
        self.metrics = {}
        
        self.configs = {
            'missing_strategy': missing_strategy,
            'categorical_strategy': categorical_strategy,
            'model': model
        }
        
        self.name = f"{self.model}_feature_engineering_{self.feature_engineering}_missing_{self.missing_strategy}_categorical_{self.categorical_strategy}"

    def __str__(self):
        desc = "\n" + "="*80
        desc += f"\nStrategy(model='{self.model}', missing='{self.missing_strategy}', categorical='{self.categorical_strategy}') => mae = {self.mae}\n"
        desc += "="*80
        return desc

    def header(self):
        header = "\n" + "="*80 + "\n"
        header += f"Model: {self.model} | Missing: {self.missing_strategy} | Categorical: {self.categorical_strategy} | Feature Engineering: {self.feature_engineering}\n"
        header += "="*80
        return header

    def preprocess(self, train_df, val_df):
        if self.missing_strategy == 'remove':
            train_df = Preprocess.remove_missing_data(train_df)
            val_df = Preprocess.remove_missing_data(val_df)
        elif self.missing_strategy == 'impute':
            train_df = Preprocess.impute_missing_data(train_df)
            val_df = Preprocess.impute_missing_data(val_df)
        elif self.missing_strategy == 'impute_with_flag':
            train_df = Preprocess.extension_to_impute_missing_data(train_df)
            val_df = Preprocess.extension_to_impute_missing_data(val_df)

        if self.feature_engineering:
            for new_feat, (operation, feat_list) in self.new_feature.items():
                if operation == "/":
                    train_df = FeatureEngineer.create_features_division(train_df, [feat_list])
                    val_df = FeatureEngineer.create_features_division(val_df, [feat_list])
                elif operation == "*":
                    train_df = FeatureEngineer.create_features_multiplication(train_df, [feat_list])
                    val_df = FeatureEngineer.create_features_multiplication(val_df, [feat_list])

        categorical_cols = Preprocess().identify_categorical_variables(train_df)['categorical']
        
        if self.categorical_strategy == 'drop':
            train_df = Preprocess.drop_categorical_variables(train_df, categorical_cols)
            val_df = Preprocess.drop_categorical_variables(val_df, categorical_cols)
        elif self.categorical_strategy == 'ordinal':
            train_df = Preprocess.ordinal_encode_categorical_variables(train_df, categorical_cols)
            val_df = Preprocess.ordinal_encode_categorical_variables(val_df, categorical_cols)
        elif self.categorical_strategy == 'one_hot':
            train_df = Preprocess.one_hot_encode_categorical_variables(train_df, categorical_cols)
            val_df = Preprocess.one_hot_encode_categorical_variables(val_df, categorical_cols)
        elif self.categorical_strategy == 'target_encode':
            train_df, val_df, self.target_encoder = Preprocess.target_encode_categorical_variables(train_df, val_df, categorical_cols, target_col=self.target)

        for column in train_df:
            Logger.info(f"{column}")

        Logger.info("Preprocess complete !")

        return train_df, val_df


    def train_and_evaluate(self, df, mi_threshold=0.01):
        train_df, val_df = Preprocess.split_for_validation(df)
        self.processed_train_df, self.processed_val_df = self.preprocess(train_df, val_df)

        Logger.info("\nCalcul du mutual information pour la sélection de features...")
        self.mutual_informations = FeatureSelection.compute_mutual_information(self.processed_train_df, target_col=self.target)
        self.metrics['mutual_informations'] = self.mutual_informations  # Store mutual information scores in metrics for logging
        Logger.info("\nMutual Information Scores:")
        for feature, score in self.mutual_informations.items():
            # If the mutual information score is below the threshold, we can consider dropping the feature
            if score <= mi_threshold:
                self.processed_train_df.drop(columns=[feature], inplace=True)
                self.processed_val_df.drop(columns=[feature], inplace=True)
                continue
            Logger.info(f"  {feature}: {score:.4f}")

        Logger.info("\nTraining the model...")

        if self.model == "RandomForestRegressor":
            # n_jobs=-1 pour utiliser tous les cœurs disponibles et accélérer l'entraînement
            self.trained_model = RandomForestRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(self.processed_train_df.drop(columns=[self.target]), self.processed_train_df[self.target])

        elif self.model == "XGBoost":
            self.trained_model = XGBRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(self.processed_train_df.drop(columns=[self.target]), self.processed_train_df[self.target])

        elif self.model == "LightGBM":
            self.trained_model = LGBMRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(self.processed_train_df.drop(columns=[self.target]), self.processed_train_df[self.target])

        elif self.model == "CatBoost":
            self.trained_model = CatBoostRegressor(random_state=42, n_estimators=100, verbose=0)
            self.trained_model.fit(self.processed_train_df.drop(columns=[self.target]), self.processed_train_df[self.target])

        predictions = self.trained_model.predict(self.processed_val_df.drop(columns=[self.target]))
        self.mae = mean_absolute_error(self.processed_val_df[self.target], predictions)
        self.rmse = mean_squared_error(self.processed_val_df[self.target], predictions)
        Logger.info(f"\nMean Absolute Error: {self.mae:.4f}")
        Logger.info(f"Root Mean Squared Error: {self.rmse:.4f}")
        self.metrics['mae'] = self.mae  # Store MAE in metrics for logging
        self.metrics['rmse'] = self.rmse  # Store RMSE in metrics for logging

        Logger.info("\nCalcul de l'importance des features selon le modèle...")
        raw_importance_model = FeatureSelection.get_model_importance(self.trained_model, self.processed_train_df.drop(columns=[self.target]).columns)
        self.importance_model = {k: float(v) for k, v in raw_importance_model.items()}
        self.metrics['importance_model'] = self.importance_model  # Store model importance in metrics for logging
        for feature, importance in self.importance_model.items():
            Logger.info(f"  {feature}: {importance:.4f}")
            
        Logger.info("\nCalcul de l'importance par permutation (peut prendre du temps)...")
        val_df_sample = self.processed_val_df.drop(columns=[self.target]).sample(min(5000, len(val_df)), random_state=42)  # Affiche un échantillon de 5 lignes du jeu de validation pour vérification
        sample_y = self.processed_val_df[self.target].loc[val_df_sample.index]
        raw_importance_permutation = FeatureSelection.compute_permutation_importance(self.trained_model, val_df_sample, sample_y)
        self.importance_permutation = {k: float(v) for k, v in raw_importance_permutation.items()}
        self.metrics['importance_permutation'] = self.importance_permutation  # Store permutation importance in metrics for logging
        for feature, importance in self.importance_permutation.items():
            Logger.info(f"  {feature}: {importance:.4f}")
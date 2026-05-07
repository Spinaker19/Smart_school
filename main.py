from sklearn.metrics import mean_absolute_error, mean_squared_error
from lib.feature_handler import FeatureSelection, FeatureEngineer
from sklearn.ensemble import RandomForestRegressor
from lib.preprocess import Preprocess
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from lib.plotter import Plotter
from lib.logger import Logger
from itertools import product
from random import shuffle
import pandas as pd
import gc

csv_path = "dataset/student_failure/train.csv"
target = 'score_examen'

missing_strategies = ['remove', 'impute', 'impute_with_flag']
categorical_strategies = ['drop', 'ordinal', 'one_hot', 'target_encode']
model_types = ["RandomForestRegressor", "XGBoost", "LightGBM", "CatBoost"]
feature_engineer = [True, False]
new_feature = {
    "productivite": ["/", ["heures_etude", "heures_sommeil"]],
    "stress": ["*", ["heures_etude", "heures_sommeil"]],
    # "serieux": ["*", ["assiduité_classe", "accès_internet"]],
    # "pression": ["*", ["difficulté_examen", "évaluation_établissement"]],
    "effort": ["*", ["heures_etude", "assiduité_classe"]],
}

class Strategy:

    def __init__(self, model="RandomForestRegressor", missing_strategy=None, categorical_strategy=None, feature_engineering=False):
        self.model = model
        self.missing_strategy = missing_strategy
        self.categorical_strategy = categorical_strategy
        self.feature_engineering = feature_engineering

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
            for new_feat, (operation, feat_list) in new_feature.items():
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
            train_df, val_df, self.target_encoder = Preprocess.target_encode_categorical_variables(train_df, val_df, categorical_cols, target_col=target)

        for column in train_df:
            Logger.info(f"{column}")

        Logger.info("Preprocess complete !")

        return train_df, val_df


    def train_and_evaluate(self, df, mi_threshold=0.01):
        train_df, val_df = Preprocess.split_for_validation(df)
        self.processed_train_df, self.processed_val_df = self.preprocess(train_df, val_df)

        Logger.info("\nCalcul du mutual information pour la sélection de features...")
        self.mutual_informations = FeatureSelection.compute_mutual_information(self.processed_train_df, target_col=target)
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
            self.trained_model.fit(self.processed_train_df.drop(columns=[target]), self.processed_train_df[target])

        elif self.model == "XGBoost":
            self.trained_model = XGBRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(self.processed_train_df.drop(columns=[target]), self.processed_train_df[target])

        elif self.model == "LightGBM":
            self.trained_model = LGBMRegressor(random_state=42, n_estimators=100, n_jobs=-1)
            self.trained_model.fit(self.processed_train_df.drop(columns=[target]), self.processed_train_df[target])

        elif self.model == "CatBoost":
            self.trained_model = CatBoostRegressor(random_state=42, n_estimators=100, verbose=0)
            self.trained_model.fit(self.processed_train_df.drop(columns=[target]), self.processed_train_df[target])

        predictions = self.trained_model.predict(self.processed_val_df.drop(columns=[target]))
        self.mae = mean_absolute_error(self.processed_val_df[target], predictions)
        self.rmse = mean_squared_error(self.processed_val_df[target], predictions)
        Logger.info(f"\nMean Absolute Error: {self.mae:.4f}")
        Logger.info(f"Root Mean Squared Error: {self.rmse:.4f}")
        self.metrics['mae'] = self.mae  # Store MAE in metrics for logging
        self.metrics['rmse'] = self.rmse  # Store RMSE in metrics for logging

        Logger.info("\nCalcul de l'importance des features selon le modèle...")
        raw_importance_model = FeatureSelection.get_model_importance(self.trained_model, self.processed_train_df.drop(columns=[target]).columns)
        self.importance_model = {k: float(v) for k, v in raw_importance_model.items()}
        self.metrics['importance_model'] = self.importance_model  # Store model importance in metrics for logging
        for feature, importance in self.importance_model.items():
            Logger.info(f"  {feature}: {importance:.4f}")
            
        Logger.info("\nCalcul de l'importance par permutation (peut prendre du temps)...")
        val_df_sample = self.processed_val_df.drop(columns=[target]).sample(min(5000, len(val_df)), random_state=42)  # Affiche un échantillon de 5 lignes du jeu de validation pour vérification
        sample_y = self.processed_val_df[target].loc[val_df_sample.index]
        raw_importance_permutation = FeatureSelection.compute_permutation_importance(self.trained_model, val_df_sample, sample_y)
        self.importance_permutation = {k: float(v) for k, v in raw_importance_permutation.items()}
        self.metrics['importance_permutation'] = self.importance_permutation  # Store permutation importance in metrics for logging
        for feature, importance in self.importance_permutation.items():
            Logger.info(f"  {feature}: {importance:.4f}")

def train_single_strategy(strategy):
    og_dataset = pd.read_csv(csv_path)
    Preprocess.display_dataset_infos(og_dataset)
    og_dataset.drop(columns=['id', 'taille_etudiant'], inplace=True) # Drop the 'id' column as it is not useful for prediction

    Logger.add_description(f"Entrainement d'un modèle {strategy.model} avec imputation des données manquantes et ajout de flags pour indiquer les valeurs initialement manquantes.\nLes variables catégorielles sont traitées avec un encodage one-hot.\nDes nouvelles features sont créées en combinant certaines features existantes (division et multiplication).\nLes performances sont évaluées avec le MAE sur un jeu de validation.")
    Logger.info(strategy.header())
    
    strategy = Strategy(strategy.model, strategy.missing_strategy, strategy.categorical_strategy, strategy.feature_engineering)
    strategy.train_and_evaluate(og_dataset.copy())
    
    Logger.info(strategy)
    Logger.save_model(strategy)


def train_all_strategies():
    og_dataset = pd.read_csv(csv_path)
    Preprocess.display_dataset_infos(og_dataset)
    og_dataset.drop(columns=['id', 'taille_etudiant'], inplace=True) # Drop the 'id' column as it is not useful for prediction

    all_strategies = [Strategy(model, missing, categorical, feature_engineering) for model, missing, categorical, feature_engineering in product(model_types, missing_strategies, categorical_strategies, feature_engineer)]
    shuffle(all_strategies) # Shuffle the strategies to have a more varied training order (not all RandomForest first, then all XGBoost, etc.)
    Logger.info(f"Total number of strategies to train: {len(all_strategies)}")
    Logger.add_description("Entrainement de plusieurs type de modèles avec différentes stratégies de gestions de données.\nIl s'occupe ici essentiellement des données manquantes et des variables categorielles.\nLes performances sont évaluées avec le MAE et le RMSE sur un set de validation.\nOn créer aussi de multiples graphiques pour visualiser ces résultats\nOn test toutes les combinaisons possibles entre les stratégies de gestion des données manquantes et des variables catégorielles.\n Ces stratégies sont: \n- Missing: remove, impute, impute_with_flag\n- Categorical: drop, ordinal, one_hot, target_encode\n- Models: RandomForestRegressor, XGBoost, LightGBM, CatBoost\n- Feature engineering: True/False")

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
        
        Plotter.prediction_error_plot(strategy.trained_model.predict(strategy.processed_val_df.drop(columns=[target])), strategy.processed_val_df[target], strategy.name, show=False, save_path=f"results/{strategy.name}/prediction_error_plot.png")
        Plotter.residuals_plot(strategy.trained_model.predict(strategy.processed_val_df.drop(columns=[target])), strategy.processed_val_df[target], strategy.name, show=False, save_path=f"results/{strategy.name}/residuals_plot.png")
        Plotter.RMSE_plot(strategy.trained_model.predict(strategy.processed_val_df.drop(columns=[target])), strategy.processed_val_df[target], strategy.name, show=False, save_path=f"results/{strategy.name}/RMSE_plot.png")
        Plotter.feature_importance_plot(strategy.trained_model, strategy.processed_val_df.drop(columns=[target]).columns, strategy.name, show=False, save_path=f"results/{strategy.name}/feature_importance_plot.png")
        Plotter.partial_dependence_plot(strategy.trained_model, strategy.processed_val_df.drop(columns=[target]), feature=strategy.processed_val_df.drop(columns=[target]).columns[0], strategy_name=strategy.name, show=False, save_path=f"results/{strategy.name}/partial_dependence_plot.png")

        i += 1
        strategy.trained_model = None # Free the now saved model from memory
        strategy.processed_df = None # Free the processed dataframe from memory
        del strategy.trained_model
        del strategy.processed_train_df
        del strategy.processed_val_df
        gc.collect() # Force garbage collection

    Plotter.comparison_plot(all_strategies, metric='mae', show=False, save_path="results/mae_comparison_plot.png")
    Plotter.comparison_plot(all_strategies, metric='rmse', show=False, save_path="results/rmse_comparison_plot.png")

    Logger.info(f"Min MAE achieved: {min(mae):.4f} => Strategy: {all_strategies[mae.index(min(mae))].name}")
    Logger.info(f"Min RMSE achieved: {min(rmse):.4f} => Strategy: {all_strategies[rmse.index(min(rmse))].name}")

def correlation_matrix_all_strategies():
    og_dataset = pd.read_csv(csv_path)
    Preprocess.display_dataset_infos(og_dataset)
    og_dataset.drop(columns=['id', 'taille_etudiant'], inplace=True) # Drop the 'id' column as it is not useful for prediction

    all_strategies = [Strategy(model, missing, categorical, feature_engineering) for model, missing, categorical, feature_engineering in product(model_types, missing_strategies, categorical_strategies, feature_engineer)]

    for strategy in all_strategies:
        Logger.info(strategy.header())
        processed_df = strategy.preprocess(og_dataset.copy())
        Plotter.plot_correlation_matrix(strategy.name, processed_df, show=False, save_path=f"results/{strategy.name}/correlation_matrix.png")

        strategy.processed_df = None # Free the processed dataframe from memory
        gc.collect() # Force garbage collection

def test():
    og_dataset = pd.read_csv(csv_path)
    Preprocess.display_dataset_infos(og_dataset)
    # og_dataset.drop(columns=['id', 'taille_etudiant'], inplace=True) # Drop the 'id' column as it is not useful for prediction
    print(og_dataset.columns)
    Plotter.plot_correlation_matrix("correlation_matrix", og_dataset, show=True)

if __name__ == "__main__":
    train_all_strategies()
    # test()
    # correlation_matrix_all_strategies()
    # train_single_strategy(Strategy(model="CatBoost", missing_strategy="impute_with_flag", categorical_strategy="one_hot", feature_engineering=True))
    # train_single_strategy(Strategy(model="XGBoost", missing_strategy="impute_with_flag", categorical_strategy="one_hot", feature_engineering=True))

from lib.preprocess import Preprocess
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from lib.logger import Logger
from itertools import product
import pandas as pd
import gc

csv_path = "dataset/student_failure/train.csv"
target = 'score_examen'

missing_strategies = ['remove', 'impute', 'impute_with_flag']
categorical_strategies = ['drop', 'ordinal', 'one_hot']

class Strategy:

    def __init__(self, missing_strategy=None, categorical_strategy=None):
        self.missing_strategy = missing_strategy
        self.categorical_strategy = categorical_strategy
        self.mae = None
        self.model = None
        self.metrics = {}
        self.configs = {
            'missing_strategy': missing_strategy,
            'categorical_strategy': categorical_strategy
        }
        self.name = f"missing_{missing_strategy}_categorical_{categorical_strategy}"

    def __str__(self):
        desc = "\n" + "="*80
        desc += f"\nStrategy(missing='{self.missing_strategy}', categorical='{self.categorical_strategy}') => mae = {self.mae}\n"
        desc += "="*80
        return desc

    def header(self):
        header = "\n" + "="*80 + "\n"
        header += f"Missing: {self.missing_strategy} | Categorical: {self.categorical_strategy}\n"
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
        processed_df = self.apply(df)
        mutual_informations = Preprocess.compute_mutual_information(processed_df, target_col=target)
        Logger.info("\nMutual Information Scores:")
        for feature, score in mutual_informations.items():
            # If the mutual information score is below the threshold, we can consider dropping the feature
            if score <= mi_threshold:
                processed_df.drop(columns=[feature], inplace=True)
                continue
            Logger.info(f"  {feature}: {score:.4f}")


        train_df, val_df = Preprocess.split_for_validation(processed_df)
        # n_jobs=-1 pour utiliser tous les cœurs disponibles et accélérer l'entraînement
        self.model = RandomForestRegressor(random_state=42, n_estimators=100, n_jobs=-1)
        self.model.fit(train_df.drop(columns=[target]), train_df[target])
        predictions = self.model.predict(val_df.drop(columns=[target]))
        mae = mean_absolute_error(val_df[target], predictions)
        Logger.info(f"\nMean Absolute Error: {mae:.4f}")
        self.mae = mae  # Store MAE for comparison across strategies
        self.metrics['mae'] = mae  # Store MAE in metrics for logging


og_dataset = pd.read_csv(csv_path)
Preprocess.display_dataset_infos(og_dataset)

all_strategies = [Strategy(missing, categorical) for missing, categorical in product(missing_strategies, categorical_strategies)]
Logger.add_description("Entrainement de Random Forest avec différentes stratégies de gestions de données.\nIl s'occupe ici essentiellement des données manquantes et des variables categorielles.\nLes performances sont évaluées avec le MAE sur un jeu de validation.\nOn test toutes les combinaisons possibles entre les stratégies de gestion des données manquantes et des variables catégorielles.\n Ces stratégies sont: \n- Missing: remove, impute, impute_with_flag\n- Categorical: drop, ordinal, one_hot")

i = 0
for strategy in all_strategies:
    Logger.info("Training number: " + str(i))
    i += 1
    Logger.info(f"  {i}/{len(all_strategies)} ({i/len(all_strategies)*100:.2f}%) completed")
    Logger.info(strategy.header())
    strategy.train_and_evaluate(og_dataset.copy())
    Logger.info(strategy)
    Logger.save_model(strategy)

    strategy.model = None # Free the now saved model from memory
    gc.collect() # Force garbage collection
from lib_ml.preprocess import Preprocess
from lib_ml.strategy import Strategy
from lib_ml.logger import Logger
from itertools import product
from lib_ml.plotter import Plotter
from postprocess import PostProcess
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


def dummy_model():
    og_dataset = pd.read_csv(csv_path)
    prediction = og_dataset[target].mean()
    mae = abs(prediction - og_dataset[target]).mean()
    rmse = ((prediction - og_dataset[target]) ** 2).mean() ** 0.5
    print(f"Dummy model - MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    return mae, rmse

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

    all_strategies = [Strategy(target, model, missing, categorical, feature_engineering, new_feature) for model, missing, categorical, feature_engineering in product(model_types, missing_strategies, categorical_strategies, feature_engineer)]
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
    
    dummy_mae, _ = dummy_model()
    pp = PostProcess(Logger._instance.results_path)
    pp.generate_all(dummy_mae=dummy_mae, show=False, save=True)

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
    strategy = Strategy(target=target,model="CatBoost", missing_strategy="remove", categorical_strategy="target_encode", feature_engineering=False)
    og_dataset.drop(columns=['id', 'taille_etudiant'], inplace=True) # Drop the 'id' column as it is not useful for prediction
    strategy.train_and_evaluate(og_dataset.copy())

if __name__ == "__main__":
    # dummy_model()
    # train_all_strategies()
    test()
    # correlation_matrix_all_strategies()
    # train_single_strategy(Strategy(model="CatBoost", missing_strategy="impute_with_flag", categorical_strategy="one_hot", feature_engineering=True))
    # train_single_strategy(Strategy(model="XGBoost", missing_strategy="impute_with_flag", categorical_strategy="one_hot", feature_engineering=True))

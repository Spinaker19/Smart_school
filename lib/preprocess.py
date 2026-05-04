import pandas as pd
from lib.logger import Logger

"""
This module provides functions for preprocessing a dataset, including checking for missing data,
identifying categorical variables, and encoding them.
It is designed to be flexible and can be extended with additional preprocessing 
techniques as needed. (Merci copilot pour ce top résumé)

Il y a donc plusieurs fonctions permettant de préprocess un dataset.
Il gère les données manquantes, les variables catégorielles.
Il permet de faire un split pour validation et de construire des folds pour la cross-validation.
Il peut aussi identifier les features les plus pertinentes en calculant l'information mutuelle avec la variable cible.

Il est d'usage de choisir une fonction pour chaque étape du préprocessing.
Donnée manquantes:
    - check_missing_data: pour analyser les données manquantes
    - remove_missing_data: pour supprimer les lignes avec des données manquantes
    - impute_missing_data: pour imputer les données manquantes avec la moyenne
    - extension_to_impute_missing_data: pour imputer les données manquantes et ajouter une colonne indiquant quelles lignes ont été imputées

Variables catégorielles:
    - identify_categorical_variables: pour identifier les variables catégorielles dans le dataset
    - drop_categorical_variables: pour supprimer les variables catégorielles identifiées
    - ordinal_encode_categorical_variables: pour encoder les variables catégorielles avec un encodage ordinal
    - one_hot_encode_categorical_variables: pour encoder les variables catégorielles avec un encodage one-hot

Split de données:
    - split_for_validation: pour diviser le dataset en ensembles d'entraînement et de validation
    - build_folds: pour construire des folds pour la cross-validation

Feature selection:
    - compute_mutual_information: pour calculer l'information mutuelle entre les features et la

"""

class Preprocess:
    @staticmethod
    def display_dataset_infos(df):
        # Display the column names and their data types
        Logger.info("=" * 80)
        Logger.info("STRUCTURE DU DATASET")
        Logger.info("=" * 80)
        Logger.info("Types de données:")
        Logger.info(df.dtypes)

        Logger.info(f"\nDimensions du dataset: {df.shape[0]} lignes, {df.shape[1]} colonnes\n")

        # Display the first few rows of the dataset
        Logger.info("\nAperçu du dataset (5 premières lignes):")
        Logger.info(df.head())
        Logger.info("\n" + "=" * 80)

    @staticmethod
    def check_missing_data(df):
        # This function can be implemented to check for missing data in the CSV
        Logger.info("=" * 80)
        Logger.info("ANALYSE DES DONNÉES MANQUANTES (TROUS)")
        Logger.info("=" * 80)

        Logger.info(f"\nDimensions du dataset: {df.shape[0]} lignes, {df.shape[1]} colonnes\n")

        # Compter les valeurs manquantes par colonne
        missing = df.isnull().sum()
        missing_percent = (missing / len(df)) * 100

        # Afficher le rapport
        Logger.info("Valeurs manquantes par colonne:")
        Logger.info("-" * 80)
        Logger.info(f"{'Colonne':<30} {'Manquantes':<15} {'Pourcentage':<15}")
        Logger.info("-" * 80)

        has_missing = False
        for col in df.columns:
            if missing[col] > 0:
                has_missing = True
                Logger.info(f"{col:<30} {missing[col]:<15} {missing_percent[col]:.2f}%")

        if not has_missing:
            Logger.info("Aucune donnée manquante ✓")

        # Résumé global
        total_missing = missing.sum()
        total_cells = df.shape[0] * df.shape[1]
        Logger.info("-" * 80)
        Logger.info(f"Total: {total_missing} valeurs manquantes sur {total_cells} ({(total_missing/total_cells)*100:.2f}%)")

        # Afficher des statistiques supplémentaires
        Logger.info("\n" + "=" * 80)
        Logger.info("STATISTIQUES SUPPLÉMENTAIRES")
        Logger.info("=" * 80)
        Logger.info(f"\nTypes de données:")
        Logger.info(df.dtypes)

        # Afficher les premières lignes
        Logger.info(f"\nAperçu (5 premières lignes):")
        Logger.info(df.head())

        # Identifier les lignes avec au moins une valeur manquante
        rows_with_missing = df.isnull().any(axis=1).sum()
        Logger.info(f"\nLignes avec au moins une donnée manquante: {rows_with_missing} ({(rows_with_missing/len(df))*100:.2f}%)")

    @staticmethod
    def remove_missing_data(df):
        # This function can be implemented to remove rows with missing data
        return df.dropna()

    @staticmethod
    def impute_missing_data(df):
        categorical_cols = Preprocess().identify_categorical_variables(df, verbose=False)['categorical']
        # This function can be implemented to impute missing data (e.g., with mean or median)
        for col in df.columns:
            if col not in categorical_cols:
                df[col] = df[col].fillna(df[col].mean())  # Impute numeric with mean
            else:
                df[col] = df[col].fillna(df[col].mode()[0])  # Impute categorical with mode
        return df

    @staticmethod
    def extension_to_impute_missing_data(df):
        # This function can be implemented to impute missing data and adding a new column indicating which rows were imputed
        df_copy = df.copy()
        categorical_cols = Preprocess().identify_categorical_variables(df, verbose=False)['categorical']
        for col in df.columns:
            if col not in categorical_cols:
                # Numeric column: impute with mean
                df_copy[f'{col}_was_imputed'] = df_copy[col].isnull()
                df_copy[col] = df_copy[col].fillna(df_copy[col].mean())
            else:
                # Categorical column: impute with mode
                df_copy[f'{col}_was_imputed'] = df_copy[col].isnull()
                df_copy[col] = df_copy[col].fillna(df_copy[col].mode()[0])
        
        return df_copy

    @staticmethod
    def identify_categorical_variables(df, threshold=0.05, verbose=True):
        """
        Identify categorical variables in a dataframe.
        
        A variable is considered categorical if:
        - It has dtype 'str' or 'object'
        - It has fewer unique values than the threshold (default: 5% of rows)
        
        Parameters
        ----------
        df : pd.DataFrame
            The input dataframe
        threshold : float, default 0.05
            Max ratio of unique values to total rows to consider as categorical.
            E.g., 0.05 means at most 5% unique values = likely categorical
        verbose : bool, default True
            Print detailed analysis
            
        Returns
        -------
        dict
            Dictionary with 'categorical' (list of col names) and 'details' (dict with stats)
        """
        
        categorical_cols = []
        details = {}
        
        for col in df.columns:
            # Check if string-like
            if df[col].dtype in ['object', 'str', 'string']:
                unique_count = df[col].nunique()
                unique_ratio = unique_count / len(df)
                
                # Check if it looks categorical
                is_categorical = unique_ratio <= threshold
                
                details[col] = {
                    'dtype': str(df[col].dtype),
                    'unique_values': unique_count,
                    'unique_ratio': unique_ratio,
                    'is_categorical': is_categorical,
                    'sample_values': df[col].dropna().unique()[:5].tolist()
                }
                
                if is_categorical:
                    categorical_cols.append(col)
        
        if verbose:
            Logger.info(f"Found {len(categorical_cols)} categorical variable(s):\n")
            for col in categorical_cols:
                info = details[col]
                Logger.info(f"  📊 {col}")
                Logger.info(f"     └─ {info['unique_values']} unique values ({info['unique_ratio']:.2%})")
                Logger.info(f"     └─ samples: {info['sample_values']}\n")
        
        return {
            'categorical': categorical_cols,
            'details': details
        }
    
    @staticmethod
    def drop_categorical_variables(df, categorical_cols):
        # This function can be implemented to drop the identified categorical variables from the dataset
        return df.drop(columns=categorical_cols)

    @staticmethod
    def ordinal_encode_categorical_variables(df, categorical_cols):
        # This function can be implemented to ordinal encode the identified categorical variables
        from sklearn.preprocessing import OrdinalEncoder
        encoder = OrdinalEncoder()
        df[categorical_cols] = encoder.fit_transform(df[categorical_cols])
        return df

    @staticmethod
    def one_hot_encode_categorical_variables(df, categorical_cols):
        # This function can be implemented to one-hot encode the identified categorical variables
        from sklearn.preprocessing import OneHotEncoder
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded = encoder.fit_transform(df[categorical_cols])
        # Create a DataFrame with the new one-hot encoded columns
        encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))
        df = df.drop(columns=categorical_cols).reset_index(drop=True)
        return pd.concat([df, encoded_df], axis=1)

    @staticmethod
    def split_for_validation(df, test_size=0.2, random_state=42):
        # This function can be implemented to split the dataset into training and validation sets based on a threshold
        # random_state allows reproducibility of the split
        # For a same random_state and test_size, the same split will be obtained
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(df, test_size=test_size, random_state=random_state)
        return train_df, val_df

    @staticmethod
    def build_folds(df, n_splits=5, random_state=42):
        # This function can be implemented to build folds for cross-validation
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = []
        for train_index, val_index in kf.split(df):
            folds.append((df.iloc[train_index], df.iloc[val_index]))
        return folds

    @staticmethod
    def compute_mutual_information(df, target_col):
        # To use this method, the dataset should not contain categorical variables (or they should be encoded) and should not contain missing data (or they should be imputed)
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
        
        # Get all columns except target
        feature_cols = [col for col in df.columns if col != target_col]
        
        # Determine if target is categorical or numeric
        if df[target_col].dtype in ['object', 'str', 'string']:
            # Use mutual_info_classif for categorical target
            mi_scores = mutual_info_classif(df[feature_cols], df[target_col], random_state=42)
        else:
            # Use mutual_info_regression for numeric target
            mi_scores = mutual_info_regression(df[feature_cols], df[target_col], random_state=42)
        
        # Create dictionary and sort by score (descending)
        mi_dict = dict(zip(feature_cols, mi_scores))
        #mi_dict = dict(sorted(mi_dict.items(), key=lambda x: x[1], reverse=True))
        
        return mi_dict

if __name__ == "__main__":
    # Paths to your files
    csv_path = "dataset/student_failure/train.csv"

    dataset = pd.read_csv(csv_path)
    Preprocess.display_dataset_infos(dataset)
    result = Preprocess.identify_categorical_variables(dataset)
    categories = result['categorical']
    print(f"\nVariables catégorielles identifiées: {categories}")

    dataset = Preprocess.remove_missing_data(dataset)
    dataset = Preprocess.ordinal_encode_categorical_variables(dataset, categories)
    mutual_information = Preprocess.compute_mutual_information(dataset, target_col='score_examen')
    print("\nMutual Information Scores:")
    for feature, score in mutual_information.items():
        print(f"  {feature}: {score:.4f}")
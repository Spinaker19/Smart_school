import pandas as pd

"""
This module provides functions for preprocessing a dataset, including checking for missing data,
identifying categorical variables, and encoding them.
It is designed to be flexible and can be extended with additional preprocessing 
techniques as needed. (Merci copilot pour ce top résumé)

Il y a donc plusieurs fonctions permettant de préprocess un dataset.
Il gère les données manquantes, les variables catégorielles.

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
"""

class Preprocess:
    @staticmethod
    def display_dataset_infos(df):
        # Display the column names and their data types
        print("=" * 80)
        print("STRUCTURE DU DATASET")
        print("=" * 80)
        print("Types de données:")
        print(df.dtypes)

        print(f"\nDimensions du dataset: {df.shape[0]} lignes, {df.shape[1]} colonnes\n")

        # Display the first few rows of the dataset
        print("\nAperçu du dataset (5 premières lignes):")
        print(df.head())
        print("\n" + "=" * 80)

    @staticmethod
    def check_missing_data(df):
        # This function can be implemented to check for missing data in the CSV
        print("=" * 80)
        print("ANALYSE DES DONNÉES MANQUANTES (TROUS)")
        print("=" * 80)

        print(f"\nDimensions du dataset: {df.shape[0]} lignes, {df.shape[1]} colonnes\n")

        # Compter les valeurs manquantes par colonne
        missing = df.isnull().sum()
        missing_percent = (missing / len(df)) * 100

        # Afficher le rapport
        print("Valeurs manquantes par colonne:")
        print("-" * 80)
        print(f"{'Colonne':<30} {'Manquantes':<15} {'Pourcentage':<15}")
        print("-" * 80)

        has_missing = False
        for col in df.columns:
            if missing[col] > 0:
                has_missing = True
                print(f"{col:<30} {missing[col]:<15} {missing_percent[col]:.2f}%")

        if not has_missing:
            print("Aucune donnée manquante ✓")

        # Résumé global
        total_missing = missing.sum()
        total_cells = df.shape[0] * df.shape[1]
        print("-" * 80)
        print(f"Total: {total_missing} valeurs manquantes sur {total_cells} ({(total_missing/total_cells)*100:.2f}%)")

        # Afficher des statistiques supplémentaires
        print("\n" + "=" * 80)
        print("STATISTIQUES SUPPLÉMENTAIRES")
        print("=" * 80)
        print(f"\nTypes de données:")
        print(df.dtypes)

        # Afficher les premières lignes
        print(f"\nAperçu (5 premières lignes):")
        print(df.head())

        # Identifier les lignes avec au moins une valeur manquante
        rows_with_missing = df.isnull().any(axis=1).sum()
        print(f"\nLignes avec au moins une donnée manquante: {rows_with_missing} ({(rows_with_missing/len(df))*100:.2f}%)")

    @staticmethod
    def remove_missing_data(df):
        # This function can be implemented to remove rows with missing data
        return df.dropna()

    @staticmethod
    def impute_missing_data(df):
        # This function can be implemented to impute missing data (e.g., with mean or median)
        return df.fillna(df.mean())

    @staticmethod
    def extension_to_impute_missing_data(df):
        # This function can be implemented to impute missing data and adding a new column indicating which rows were imputed
        imputed_df = df.fillna(df.mean())
        imputed_df['was_imputed'] = df.isnull().any(axis=1)
        return imputed_df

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
            print(f"Found {len(categorical_cols)} categorical variable(s):\n")
            for col in categorical_cols:
                info = details[col]
                print(f"  📊 {col}")
                print(f"     └─ {info['unique_values']} unique values ({info['unique_ratio']:.2%})")
                print(f"     └─ samples: {info['sample_values']}\n")
        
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
        encoder = OneHotEncoder(sparse=False, drop='first')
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


if __name__ == "__main__":
    # Paths to your files
    csv_path = "student_dataset/student_failure/train.csv"

    dataset = pd.read_csv(csv_path)
    display_dataset_infos(dataset)
    result = Preprocess().identify_categorical_variables(dataset)
    categories = result['categorical']
    print(f"\nVariables catégorielles identifiées: {categories}")
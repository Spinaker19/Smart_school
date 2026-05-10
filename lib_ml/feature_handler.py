class FeatureSelection:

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

    @staticmethod
    def compute_permutation_importance(model, X, y):
        from sklearn.inspection import permutation_importance
        result = permutation_importance(model, X, y, n_repeats=10, random_state=42)
        importance_dict = dict(zip(X.columns, result.importances_mean))
        return importance_dict


    @staticmethod
    def get_model_importance(trained_model, feature_names):
        if hasattr(trained_model, 'get_feature_importance'): # Cas CatBoost
            importances = trained_model.get_feature_importance()
        else: # Cas XGBoost, LightGBM, RF
            importances = trained_model.feature_importances_
            
        importance_dict = dict(zip(feature_names, importances))
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))

class FeatureEngineer:

    @staticmethod
    def create_features_division(df, feature_pairs):
        for (feat1, feat2) in feature_pairs:
            if feat1 in df.columns and feat2 in df.columns:
                new_col_name = f"{feat1}_x_{feat2}"
                df[new_col_name] = df[feat1] / (df[feat2] + 1e-8)  # Add small value to avoid division by zero
        return df

    @staticmethod
    def create_features_multiplication(df, feature_pairs):
        for (feat1, feat2) in feature_pairs:
            print(f"Creating feature: {feat1}_x_{feat2}")
            if feat1 in df.columns and feat2 in df.columns:
                new_col_name = f"{feat1}_x_{feat2}"
                df[new_col_name] = df[feat1] * df[feat2]
        return df
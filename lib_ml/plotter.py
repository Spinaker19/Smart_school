import matplotlib.pyplot as plt
from .logger import Logger
import numpy as np
import seaborn as sns

class Plotter:

    @staticmethod
    def prediction_error_plot(y_true, y_pred, strategy_name, show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé

        plt.figure(figsize=(8, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Prediction Error Plot - {strategy_name}')
        plt.grid()

        if save_path:
            Logger.save_figure(plt, "prediction_error_plot", strategy_name)
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire


    @staticmethod
    def residuals_plot(y_true, y_pred, strategy_name, show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé

        residuals = y_true - y_pred
        plt.figure(figsize=(8, 6))
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title(f'Residuals Plot - {strategy_name}')
        plt.grid()
        if save_path:
            Logger.save_figure(plt, "residuals_plot", strategy_name)
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire

    @staticmethod
    def feature_importance_plot(model, feature_names, strategy_name, show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(10, 6))
        plt.title(f'Feature Importances - {strategy_name}')
        plt.bar(range(len(importances)), importances[indices], align='center')
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
        plt.xlim([-1, len(importances)])
        plt.tight_layout()
        if save_path:
            Logger.save_figure(plt, "feature_importance_plot", strategy_name)
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire


    @staticmethod
    def partial_dependence_plot(model, X, feature, strategy_name, show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé

        from sklearn.inspection import PartialDependenceDisplay
        plt.figure(figsize=(8, 6))
        PartialDependenceDisplay.from_estimator(model, X, [feature])
        plt.suptitle(f'Partial Dependence Plot - {strategy_name}')
        plt.tight_layout()
        if save_path:
            Logger.save_figure(plt, "partial_dependence_plot", strategy_name)
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire

    @staticmethod
    def RMSE_plot(y_true, y_pred, strategy_name, show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé

        from sklearn.metrics import mean_squared_error
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        plt.figure(figsize=(8, 6))
        plt.bar(['RMSE'], [rmse], color='orange')
        plt.title(f'Root Mean Squared Error - {strategy_name}')
        plt.ylabel('RMSE')
        plt.ylim(0, rmse * 1.5)
        plt.grid(axis='y')
        if save_path:
            Logger.save_figure(plt, "RMSE_plot", strategy_name)
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire

    @staticmethod
    def comparison_plot(strategies, metric='mae', show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé
        
        strategy_names = [strategy.name for strategy in strategies]
        metric_values = [getattr(strategy, metric) for strategy in strategies]

        plt.figure(figsize=(12, 6))
        plt.bar(strategy_names, metric_values, color='skyblue')
        plt.xticks(rotation=90)
        plt.ylabel(metric.upper())
        plt.title(f'Comparison of Strategies based on {metric.upper()}')
        plt.grid(axis='y')

        if save_path:
            Logger.save_comparison_plot(plt, f"{metric}_comparison_plot")
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire

    @staticmethod
    def training_history(train_accs, val_accs, train_losses, val_losses, model_name, show=True, save_path=None):
        if not show and save_path is None:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(train_accs) + 1)

        ax1.plot(epochs, train_accs, label="train")
        ax1.plot(epochs, val_accs,   label="val")
        ax1.set_title("Accuracy")
        ax1.set_xlabel("Epoch")
        ax1.legend()

        ax2.plot(epochs, train_losses, label="train")
        ax2.plot(epochs, val_losses,   label="val")
        ax2.set_title("Loss")
        ax2.set_xlabel("Epoch")
        ax2.legend()

        plt.tight_layout()
        if save_path:
            Logger.save_figure(fig, "training_history", model_name)
        if show:
            plt.show()
        plt.close('all')

    @staticmethod
    def plot_correlation_matrix(strategy_name, df, show=True, save_path=None):
        if not show and save_path is None:
            return  # Ne rien faire si ni affichage ni sauvegarde n'est demandé
        plt.figure(figsize=(12, 10))
        # On ne corrèle que le numérique
        sns.heatmap(df.select_dtypes(include=[np.number]).corr(), 
                    annot=True, fmt=".2f", cmap='coolwarm', square=True)
        plt.title("Matrice de Corrélation")
        if save_path:
            Logger.save_comparison_plot(plt, f"{strategy_name}_correlation_matrix")
        if show:
            plt.show()
        plt.close('all')  # Ferme la figure pour libérer de la mémoire
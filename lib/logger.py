from datetime import datetime as Date
import logging
import json
import os

"""
Logger class, as singleton, meaning it can be instantiated only once.
You can then call it from anywhere in the project.
Its purpose is to log messages, save configurations and models,
and save everything in a results folder with a timestamp.

The architecture of the results folder is as follows:
results/
    2024-06-01_12-00-00/
        logs.txt
        description.txt
        model1/
            configs.json
            metrics.json
            model.pkl
        model2/
            configs.json
            metrics.json
            model.pkl
        ...
"""

class Logger:
    # Guarantee a single instance of Logger (Singleton pattern)
    _instance = None

    def __new__(cls):
        """Singleton pattern : une seule instance"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return  # Évite de réinitialiser
        
        self._initialized = True
        self.logs = []
        self.configs = []
        self.models = []
        self.results_path = f"results/{Date.now().strftime("%Y-%m-%d_%H-%M-%S")}"
        os.makedirs(self.results_path, exist_ok=True)
        
        # Setup logging standard Python
        self._python_logger = logging.getLogger('main_logger')
        self._python_logger.setLevel(logging.DEBUG)
        
        # Handler fichier
        file_handler = logging.FileHandler(f"{self.results_path}/logs.txt")
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        self._python_logger.addHandler(file_handler)
        
        # Handler console
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))
        self._python_logger.addHandler(console_handler)
    
    @classmethod
    def _ensure_initialized(cls):
        if cls._instance is None:
            cls()
        
    @classmethod
    def info(cls, message):
        cls._ensure_initialized()
        cls._instance._python_logger.info(message)

    @classmethod
    def warning(cls, message):
        cls._ensure_initialized()
        cls._instance._python_logger.warning(message)

    @classmethod
    def error(cls, message):
        cls._ensure_initialized()
        cls._instance._python_logger.error(message)

    @classmethod
    def add_description(cls, description):
        cls._ensure_initialized()
        with open(f"{cls._instance.results_path}/description.txt", "w") as f:
            f.write(description)

    @classmethod
    def save_model(cls, strategy):
        cls._ensure_initialized()
        model_path = f"{cls._instance.results_path}/{strategy.name}"
        os.makedirs(model_path, exist_ok=True)
        
        # Sauvegarde des configs
        if strategy.configs:
            with open(f"{model_path}/configs.json", "w") as f:
                json.dump(strategy.configs, f)
        
        # Sauvegarde des metrics
        if strategy.metrics:
            with open(f"{model_path}/metrics.json", "w") as f:
                json.dump(strategy.metrics, f)
        
        # Sauvegarde du modèle (exemple avec pickle)
        import pickle
        with open(f"{model_path}/model.pkl", "wb") as f:
            pickle.dump(strategy.model, f)

        # Sauvegarde de la stratégie complète (configs + metrics + modèle)
        with open(f"{model_path}/strategy.pkl", "wb") as f:
            pickle.dump(strategy, f)

        # Redondans, il est techniquement dans strategy.pkl, mais on peut aussi le sauvegarder séparément pour plus de clarté
        if strategy.categorical_strategy == 'target_encode' and hasattr(strategy, 'target_encoder'):
            with open(f"{model_path}/target_encoder.pkl", "wb") as f:
                pickle.dump(strategy.target_encoder, f)

        cls._instance.info(f"Model saved for strategy: {strategy.name}")

    @classmethod
    def save_figure(cls, fig, fig_name, strategy_name):
        cls._ensure_initialized()
        fig_path = f"{cls._instance.results_path}/{strategy_name}"
        os.makedirs(fig_path, exist_ok=True)
        fig.savefig(f"{fig_path}/{fig_name}.png")
        cls._instance.info(f"Figure saved: {fig_name}.png for strategy: {strategy_name}")

    @classmethod
    def save_comparison_plot(cls, fig, fig_name):
        cls._ensure_initialized()
        fig_path = f"{cls._instance.results_path}"
        os.makedirs(fig_path, exist_ok=True)
        fig.savefig(f"{fig_path}/{fig_name}.png")
        cls._instance.info(f"Comparison figure saved: {fig_name}.png")

if __name__ == "__main__":
    Logger.info("This is an info message.")
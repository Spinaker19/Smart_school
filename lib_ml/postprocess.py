import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import pandas as pd
class PostProcess:

    def __init__(self, results_path: str):
        self.results_path = results_path
        self.data = self._load_all_metrics()

    def _load_all_metrics(self) -> dict:
        data = {}
        for name in os.listdir(self.results_path):
            if "." in name:
                continue
            metrics_file = os.path.join(self.results_path, name, "metrics.json")
            if not os.path.exists(metrics_file):
                continue
            with open(metrics_file) as f:
                data[name] = json.load(f)
        return data

    def _parse_name(self, name: str) -> dict:
        """Extract model, missing, categorical, feature_engineering from strategy name."""
        import re
        model             = re.search(r"^(.+?)_feature_engineering",   name).group(1)
        feature_engineering = re.search(r"_feature_engineering_(\w+?)_missing_", name).group(1) == "True"
        missing           = re.search(r"_missing_(.+?)_categorical_",  name).group(1)
        categorical       = re.search(r"_categorical_(.+)$",           name).group(1)
        return {
            "model": model,
            "feature_engineering": feature_engineering,
            "missing": missing,
            "categorical": categorical,
        }

    def _save_fig(self, fig, name: str):
        plots_dir = os.path.join(self.results_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        fig.savefig(os.path.join(plots_dir, f"{name}.png"), dpi=150, bbox_inches="tight")

    def _build_dataframe(self) -> pd.DataFrame:
        rows = []
        for name, metrics in self.data.items():
            info = self._parse_name(name)
            info["mae"] = metrics["mae"]
            info["rmse"] = metrics["rmse"]
            info["name"] = name
            rows.append(info)
        return pd.DataFrame(rows)

    # ── 1. Heatmap MAE : model × categorical_strategy ────────────────────────
    def heatmap_model_vs_categorical(self, show=True, save=False):
        df = self._build_dataframe()
        pivot = df.groupby(["model", "categorical"])["mae"].mean().unstack()

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(
            pivot, annot=True, fmt=".3f", cmap="RdYlGn_r",
            linewidths=0.5, ax=ax, cbar_kws={"label": "MAE moyen"},
        )
        ax.set_ylabel("Modèle")
        plt.tight_layout()
        if save:
            self._save_fig(fig,"heatmap_model_vs_categorical")
        if show:
            plt.show()
        plt.close("all")

    # ── 1b. Heatmap MAE : model × missing_strategy ───────────────────────────
    def heatmap_model_vs_missing(self, show=True, save=False):
        df = self._build_dataframe()
        pivot = df.groupby(["model", "missing"])["mae"].mean().unstack()

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(
            pivot, annot=True, fmt=".3f", cmap="RdYlGn_r",
            linewidths=0.5, ax=ax, cbar_kws={"label": "MAE moyen"},
        )
        ax.set_ylabel("Modèle")
        plt.tight_layout()
        if save:
            self._save_fig(fig, "heatmap_model_vs_missing")
        if show:
            plt.show()
        plt.close("all")

    # ── 1c. Heatmap MAE : missing × categorical ───────────────────────────────
    def heatmap_missing_vs_categorical(self, show=True, save=False):
        df = self._build_dataframe()
        pivot = df.groupby(["missing", "categorical"])["mae"].mean().unstack()

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(
            pivot, annot=True, fmt=".3f", cmap="RdYlGn_r",
            linewidths=0.5, ax=ax, cbar_kws={"label": "MAE moyen"},
        )
        ax.set_ylabel("Valeurs manquantes")
        plt.tight_layout()
        if save:
            self._save_fig(fig, "heatmap_missing_vs_categorical")
        if show:
            plt.show()
        plt.close("all")

    # ── 2. Box plot MAE par modèle ────────────────────────────────────────────
    def boxplot_mae_by_model(self, show=True, save=False):
        df = self._build_dataframe()
        order = df.groupby("model")["mae"].median().sort_values().index.tolist()

        fig, ax = plt.subplots(figsize=(8, 5))
        df_plot = [df[df["model"] == m]["mae"].values for m in order]
        bp = ax.boxplot(df_plot, labels=order, patch_artist=True, notch=False)

        colors = sns.color_palette("Set2", len(order))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)

        ax.set_ylabel("MAE")
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig,"boxplot_mae_by_model")
        if show:
            plt.show()
        plt.close("all")

    # ── 3. Dummy baseline vs meilleur modèle ─────────────────────────────────
    def baseline_comparison(self, dummy_mae: float, show=True, save=False):
        df = self._build_dataframe()
        best_idx = df["mae"].idxmin()
        best_row = df.loc[best_idx]

        labels = ["Dummy\n(moyenne)", f"Meilleur modèle\n({best_row['model']})"]
        values = [dummy_mae, best_row["mae"]]
        colors = ["#d9534f", "#5cb85c"]

        fig, ax = plt.subplots(figsize=(6, 5))
        bars = ax.bar(labels, values, color=colors, width=0.4, edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{val:.3f}", ha="center", va="bottom", fontweight="bold")

        ax.set_ylim(0, dummy_mae * 1.2)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        gain = (1 - best_row["mae"] / dummy_mae) * 100
        ax.text(0.5, 0.92, f"Réduction de l'erreur : {gain:.1f}%",
                ha="center", transform=ax.transAxes,
                fontsize=11, color="steelblue", fontweight="bold")
        plt.tight_layout()
        if save:
            self._save_fig(fig,"baseline_comparison")
        if show:
            plt.show()
        plt.close("all")

    # ── 4a. Impact de la stratégie missing ───────────────────────────────────
    def impact_missing_strategy(self, show=True, save=False):
        df = self._build_dataframe()
        order = df.groupby("missing")["mae"].mean().sort_values().index.tolist()
        means = df.groupby("missing")["mae"].mean().reindex(order)
        stds  = df.groupby("missing")["mae"].std().reindex(order)

        fig, ax = plt.subplots(figsize=(6, 4))
        colors = sns.color_palette("Set2", len(order))
        bars = ax.bar(order, means, yerr=stds, color=colors, capsize=5, edgecolor="white")
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("MAE moyen")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig,"impact_missing_strategy")
        if show:
            plt.show()
        plt.close("all")

    # ── 4b. Impact de l'encodage catégoriel ──────────────────────────────────
    def impact_categorical_strategy(self, show=True, save=False):
        df = self._build_dataframe()
        order = df.groupby("categorical")["mae"].mean().sort_values().index.tolist()
        means = df.groupby("categorical")["mae"].mean().reindex(order)
        stds  = df.groupby("categorical")["mae"].std().reindex(order)

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = sns.color_palette("Set2", len(order))
        bars = ax.bar(order, means, yerr=stds, color=colors, capsize=5, edgecolor="white")
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("MAE moyen")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig,"impact_categorical_strategy")
        if show:
            plt.show()
        plt.close("all")

    # ── 4c. Impact du feature engineering ────────────────────────────────────
    def impact_feature_engineering(self, show=True, save=False):
        df = self._build_dataframe()
        means = df.groupby("feature_engineering")["mae"].mean()
        stds  = df.groupby("feature_engineering")["mae"].std()
        labels = ["Sans FE", "Avec FE"]
        values = [means[False], means[True]]
        errors = [stds[False], stds[True]]

        fig, ax = plt.subplots(figsize=(5, 4))
        colors = sns.color_palette("Set2", 2)
        bars = ax.bar(labels, values, yerr=errors, color=colors, capsize=5,
                      width=0.4, edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig,"impact_feature_engineering")
        if show:
            plt.show()
        plt.close("all")

    # ── 5. Mutual information du meilleur modèle ─────────────────────────────
    def mutual_information_plot(self, show=True, save=False):
        df = self._build_dataframe()
        best_name = df.loc[df["mae"].idxmin(), "name"]
        mi = self.data[best_name]["mutual_informations"]

        features = list(mi.keys())
        scores   = list(mi.values())
        sorted_pairs = sorted(zip(scores, features), reverse=True)
        scores, features = zip(*sorted_pairs)

        colors = ["#d9534f" if s <= 0.01 else "#5cb85c" for s in scores]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(features, scores, color=colors, edgecolor="white")
        ax.axvline(0.01, color="red", linestyle="--", linewidth=1, label="Seuil (0.01)")
        ax.legend()
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig,"mutual_information")
        if show:
            plt.show()
        plt.close("all")

    # ── 6. Importance modèle vs permutation ──────────────────────────────────
    def importance_comparison(self, show=True, save=False):
        df = self._build_dataframe()
        best_name = df.loc[df["mae"].idxmin(), "name"]
        imp_model = self.data[best_name]["importance_model"]
        imp_perm  = self.data[best_name]["importance_permutation"]

        features = list(imp_model.keys())
        model_vals = np.array([imp_model[f] for f in features])
        perm_vals  = np.array([imp_perm.get(f, 0) for f in features])

        # Normalise to % for readability
        model_vals = model_vals / model_vals.sum() * 100
        perm_vals  = np.clip(perm_vals, 0, None)
        if perm_vals.sum() > 0:
            perm_vals = perm_vals / perm_vals.sum() * 100

        x = np.arange(len(features))
        width = 0.38

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - width / 2, model_vals, width, label="Importance modèle", color="#4c9be8")
        ax.bar(x + width / 2, perm_vals,  width, label="Importance permutation", color="#f0a500")
        ax.set_xticks(x)
        ax.set_xticklabels(features, rotation=30, ha="right")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        if save:
            self._save_fig(fig,"importance_comparison")
        if show:
            plt.show()
        plt.close("all")

    # ── Tout générer d'un coup ────────────────────────────────────────────────
    def generate_all(self, dummy_mae: float, show=True, save=False):
        self.baseline_comparison(dummy_mae,        show=show, save=save)
        self.heatmap_model_vs_categorical(          show=show, save=save)
        self.heatmap_model_vs_missing(              show=show, save=save)
        self.heatmap_missing_vs_categorical(        show=show, save=save)
        self.boxplot_mae_by_model(                  show=show, save=save)
        self.impact_missing_strategy(               show=show, save=save)
        self.impact_categorical_strategy(           show=show, save=save)
        self.impact_feature_engineering(            show=show, save=save)
        self.mutual_information_plot(               show=show, save=save)
        self.importance_comparison(                 show=show, save=save)


if __name__ == "__main__":
    DUMMY_MAE = 15.5939

    pp = PostProcess("results/3rd")
    pp.generate_all(dummy_mae=DUMMY_MAE, show=True, save=True)
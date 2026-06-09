from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, PROJECT_ROOT, TARGET_COLUMN


DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures"


def configure_charts() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["axes.titlesize"] = 14


def descriptive_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    """retorna as principais estatísticas descritivas solicitadas no trabalho."""
    return dataframe.describe(include="all").transpose()


def save_eda_figures(
    dataframe: pd.DataFrame,
    output_dir: str | Path = DEFAULT_FIGURES_DIR,
) -> list[Path]:
    """gera e salva os principais gráficos da análise exploratória."""
    configure_charts()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=dataframe, x=TARGET_COLUMN, bins=50, kde=True, ax=axes[0])
    axes[0].set_title("Distribuicao do preco")
    sns.histplot(data=dataframe, x="carat", bins=50, kde=True, ax=axes[1])
    axes[1].set_title("Distribuicao do peso em quilates")
    generated.append(_save(fig, output_dir / "01_distribuicoes.png"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, column in zip(axes, CATEGORICAL_COLUMNS):
        sns.boxplot(data=dataframe, x=column, y=TARGET_COLUMN, ax=axis)
        axis.set_title(f"Preco por {column}")
        axis.tick_params(axis="x", rotation=35)
    generated.append(_save(fig, output_dir / "02_boxplots_categoricos.png"))

    numeric_with_target = NUMERIC_COLUMNS + [TARGET_COLUMN]
    correlation = dataframe[numeric_with_target].corr()
    fig, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        ax=axis,
    )
    axis.set_title("Correlacao entre variaveis numericas")
    generated.append(_save(fig, output_dir / "03_correlacao.png"))

    sample = dataframe.sample(n=min(5000, len(dataframe)), random_state=42)
    fig, axis = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=sample,
        x="carat",
        y=TARGET_COLUMN,
        hue="cut",
        alpha=0.6,
        ax=axis,
    )
    axis.set_title("Relacao entre quilates e preco")
    generated.append(_save(fig, output_dir / "04_carat_preco.png"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for axis, column in zip(axes, ["x", "y", "z"]):
        sns.scatterplot(
            data=sample,
            x=column,
            y=TARGET_COLUMN,
            alpha=0.35,
            ax=axis,
        )
        axis.set_title(f"Preco por dimensao {column}")
    generated.append(_save(fig, output_dir / "05_dimensoes_preco.png"))

    return generated


def _save(figure: plt.Figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path

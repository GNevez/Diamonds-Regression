from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "diamonds.csv"

EXPECTED_COLUMNS = {
    "carat",
    "cut",
    "color",
    "clarity",
    "depth",
    "table",
    "price",
    "x",
    "y",
    "z",
}

CATEGORICAL_COLUMNS = ["cut", "color", "clarity"]
NUMERIC_COLUMNS = ["carat", "depth", "table", "x", "y", "z"]
TARGET_COLUMN = "price"


def load_diamonds(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """carrega o arquivo CSV local de diamantes e valida sua estrutura."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Expected data/diamonds.csv."
        )

    dataframe = pd.read_csv(path)
    missing_columns = EXPECTED_COLUMNS.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Dataset schema is invalid. Missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    return dataframe


def clean_diamonds(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    remove registros fisicamente inválidos.

    um diamante não pode ter preço, quilates ou dimensões menores ou iguais a zero.
    valores estatisticamente extremos são mantidos porque diamantes grandes e caros
    podem ser observações legítimas e não devem ser descartados sem evidência.
    """
    cleaned = dataframe.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.dropna(subset=list(EXPECTED_COLUMNS))
    rows_after_missing = len(cleaned)

    positive_columns = ["carat", "price", "x", "y", "z"]
    valid_dimensions = (cleaned[positive_columns] > 0).all(axis=1)
    cleaned = cleaned.loc[valid_dimensions].copy()

    report = {
        "initial_rows": initial_rows,
        "missing_rows_removed": initial_rows - rows_after_missing,
        "invalid_physical_rows_removed": rows_after_missing - len(cleaned),
        "final_rows": len(cleaned),
    }
    return cleaned, report


def split_features_target(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """separa as variáveis preditoras da variável alvo de preço."""
    return dataframe.drop(columns=TARGET_COLUMN), dataframe[TARGET_COLUMN]

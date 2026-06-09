import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    PROJECT_ROOT,
    split_features_target,
)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )


def build_models() -> dict[str, object]:
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }


def train_and_evaluate(
    dataframe: pd.DataFrame,
    output_dir: str | Path = PROJECT_ROOT,
    cv_folds: int = 5,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    reports_dir = output_dir / "reports"
    models_dir = output_dir / "models"
    for directory in (figures_dir, reports_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    X, y = split_features_target(dataframe)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    results: list[dict[str, float | str]] = []
    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "r2": "r2",
    }

    for name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)

        cv_result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
        )

        mse = mean_squared_error(y_test, predicted)
        results.append(
            {
                "model": name,
                "mae": mean_absolute_error(y_test, predicted),
                "mse": mse,
                "rmse": np.sqrt(mse),
                "r2": r2_score(y_test, predicted),
                "cv_mae_mean": -cv_result["test_mae"].mean(),
                "cv_rmse_mean": np.sqrt(-cv_result["test_mse"]).mean(),
                "cv_r2_mean": cv_result["test_r2"].mean(),
                "cv_r2_std": cv_result["test_r2"].std(),
            }
        )
        fitted_models[name] = pipeline
        predictions[name] = predicted
        joblib.dump(pipeline, models_dir / f"{name}.joblib", compress=3)

    metrics = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    metrics.to_csv(reports_dir / "model_metrics.csv", index=False)
    (reports_dir / "model_metrics.json").write_text(
        json.dumps(metrics.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )

    best_model_name = str(metrics.loc[0, "model"])
    _save_prediction_chart(
        y_test,
        predictions[best_model_name],
        best_model_name,
        figures_dir / "06_real_vs_previsto.png",
    )
    _save_residual_chart(
        y_test,
        predictions[best_model_name],
        best_model_name,
        figures_dir / "07_residuos.png",
    )

    if "random_forest" in fitted_models:
        _save_feature_importance(
            fitted_models["random_forest"],
            figures_dir / "08_importancia_variaveis.png",
            reports_dir / "feature_importance.csv",
        )

    split_summary = {
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": 42,
        "test_size": 0.20,
        "cv_folds": cv_folds,
        "best_model_by_rmse": best_model_name,
    }
    (reports_dir / "training_summary.json").write_text(
        json.dumps(split_summary, indent=2),
        encoding="utf-8",
    )
    return metrics, fitted_models


def _save_prediction_chart(
    actual: pd.Series,
    predicted: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    sns.scatterplot(x=actual, y=predicted, alpha=0.35, ax=axis)
    limits = [
        min(float(actual.min()), float(predicted.min())),
        max(float(actual.max()), float(predicted.max())),
    ]
    axis.plot(limits, limits, linestyle="--", color="red")
    axis.set(
        title=f"Valores reais versus previstos: {model_name}",
        xlabel="Preco real",
        ylabel="Preco previsto",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _save_residual_chart(
    actual: pd.Series,
    predicted: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    residuals = actual.to_numpy() - predicted
    fig, axis = plt.subplots(figsize=(9, 6))
    sns.scatterplot(x=predicted, y=residuals, alpha=0.35, ax=axis)
    axis.axhline(0, linestyle="--", color="red")
    axis.set(
        title=f"Analise de residuos: {model_name}",
        xlabel="Preco previsto",
        ylabel="Residuo (real - previsto)",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _save_feature_importance(
    pipeline: Pipeline,
    figure_path: Path,
    report_path: Path,
) -> None:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(report_path, index=False)

    top_features = importance.head(15).sort_values("importance")
    fig, axis = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_features, x="importance", y="feature", ax=axis)
    axis.set_title("15 variaveis mais importantes no Random Forest")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

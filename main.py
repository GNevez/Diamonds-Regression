from src.analysis import descriptive_statistics, save_eda_figures
from src.data import PROJECT_ROOT, clean_diamonds, load_diamonds
from src.train import train_and_evaluate


def main() -> None:
    dataframe = load_diamonds()
    cleaned, cleaning_report = clean_diamonds(dataframe)

    print("Relatorio de limpeza:")
    for key, value in cleaning_report.items():
        print(f"  {key}: {value}")

    statistics = descriptive_statistics(cleaned)
    statistics.to_csv(PROJECT_ROOT / "reports" / "descriptive_statistics.csv")

    generated_figures = save_eda_figures(cleaned)
    print(f"\nGraficos de EDA gerados: {len(generated_figures)}")

    metrics, _ = train_and_evaluate(cleaned)
    print("\nComparacao dos modelos:")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()


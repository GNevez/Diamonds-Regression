# Previsao de Precos de Diamantes

Projeto de Machine Learning do Grupo 5. Embora o PDF indique Wine para esse grupo,
o tema definido para o trabalho e o dataset **Diamonds**, tratado como um problema
de regressao supervisionada.

## Objetivo

Prever `price` usando peso, dimensoes e caracteristicas de qualidade do diamante:

- Numericas: `carat`, `depth`, `table`, `x`, `y`, `z`
- Categoricas: `cut`, `color`, `clarity`
- Alvo: `price`

O projeto compara `LinearRegression`, `Ridge` e `RandomForestRegressor` usando MAE,
MSE, RMSE, R2 e validacao cruzada com cinco particoes.

## Estrutura

```text
diamonds-ml/
|-- data/diamonds.csv
|-- figures/
|-- models/
|-- notebooks/diamonds_analysis.ipynb
|-- reports/
|-- src/
|   |-- analysis.py
|   |-- data.py
|   `-- train.py
|-- main.py
`-- requirements.txt
```

## Como executar

Requer Python 3.11 ou superior.

```powershell
cd diamonds-ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Para usar o notebook:

```powershell
jupyter lab notebooks/diamonds_analysis.ipynb
```

Execute todas as celulas em ordem. O notebook procura o CSV local em
`data/diamonds.csv`, portanto nao depende de internet.

## Decisoes metodologicas

- Registros com `carat`, `price`, `x`, `y` ou `z` menores ou iguais a zero sao
  removidos por serem fisicamente invalidos.
- Outliers estatisticos sao mantidos: diamantes grandes e caros podem ser casos
  legitimos.
- O conjunto e separado em 80% para treino e 20% para teste com
  `random_state=42`.
- Transformacoes sao ajustadas somente sobre os dados de treino por meio de
  `Pipeline`, evitando vazamento de dados.
- Variaveis numericas recebem imputacao por mediana e padronizacao.
- Variaveis categoricas recebem imputacao pela moda e One-Hot Encoding.

## Entregaveis gerados

Ao executar `python main.py`, o projeto produz:

- Estatisticas e metricas em `reports/`
- Modelos treinados em `models/`
- Graficos de EDA e avaliacao em `figures/`

## Fonte dos dados

Dataset Diamonds distribuido no repositorio `seaborn-data`:
https://github.com/mwaskom/seaborn-data


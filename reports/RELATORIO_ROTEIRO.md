# Previsão de Preços de Diamantes com Machine Learning

## 1. Introdução

Apresente a importância da precificação de diamantes e explique que o objetivo do
projeto é prever o preço usando atributos físicos e de qualidade. Informe que se
trata de regressão supervisionada.

## 2. Metodologia

### 2.1 Dataset

Descreva as 53.940 observações, as nove variáveis preditoras e o alvo `price`.
Explique as escalas de corte, cor e pureza.

### 2.2 Limpeza

Informe quantos valores faltantes foram encontrados e quantos registros com dimensões
fisicamente inválidas foram removidos. Justifique a preservação dos valores extremos.

### 2.3 Análise exploratória

Inclua:

- distribuição de preço e quilates;
- boxplots por corte, cor e pureza;
- matriz de correlação;
- relação entre quilates e preço;
- interpretação dos padrões.

### 2.4 Pré-processamento

Descreva a separação 80/20, a semente 42, a padronização das variáveis numéricas e
o One-Hot Encoding das variáveis categóricas. Explique como o uso de Pipeline evita
vazamento dos dados de teste.

### 2.5 Modelos

Explique brevemente:

- Regressão Linear como baseline;
- Ridge como modelo linear regularizado;
- Random Forest como modelo não linear baseado em árvores.

## 3. Resultados

Copie a tabela gerada em `model_metrics.csv`. Compare MAE, RMSE, R2 e os resultados
da validação cruzada. Inclua os gráficos de valores reais versus previstos, resíduos
e importância das variáveis.

## 4. Discussão

Responda:

1. Qual modelo teve melhor desempenho?
2. O ganho de desempenho compensa a menor interpretabilidade?
3. Em quais faixas de preço o erro foi maior?
4. Quais atributos mais influenciaram o modelo?
5. Quais variáveis importantes do mercado real não existem no dataset?

## 5. Conclusão

Resuma os resultados sem afirmar que o modelo determina o valor real de qualquer
diamante. Destaque limitações, possíveis mudanças de preço ao longo do tempo e
melhorias futuras, como ajuste de hiperparâmetros e dados mais recentes.

## 6. Referências

Use as referências do notebook e formate-as conforme a orientação acadêmica exigida.


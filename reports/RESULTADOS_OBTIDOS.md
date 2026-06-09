# Resultados obtidos

Após a limpeza, o dataset passou de 53.940 para 53.920 registros. Não havia valores
faltantes. Foram removidas 20 observações com pelo menos uma dimensão física igual a
zero.

## Comparação dos modelos

| Modelo | MAE | RMSE | R2 | R2 médio na validação cruzada |
|---|---:|---:|---:|---:|
| Random Forest | 263,41 | 519,12 | 0,9832 | 0,9802 |
| Ridge | 726,07 | 1.131,48 | 0,9201 | 0,9137 |
| Regressão Linear | 726,30 | 1.135,94 | 0,9195 | 0,9098 |

O Random Forest apresentou o melhor resultado. Seu erro absoluto médio foi de
aproximadamente 263 unidades monetárias, e o modelo explicou cerca de 98,32% da
variação dos preços no conjunto de teste.

O desempenho superior do Random Forest indica que a relação entre os atributos e o
preço não é completamente linear. Isso também aparece na relação curva entre quilates
e preço. Ridge e Regressão Linear tiveram resultados próximos, mostrando que a
regularização trouxe uma melhora pequena sobre o modelo linear básico.

## Interpretação

O peso em quilates e as dimensões físicas possuem forte associação com o preço. As
variáveis de corte, cor e pureza também contribuem, mas precisam ser analisadas em
conjunto com o tamanho. Uma comparação isolada entre categorias pode ser enganosa
porque cada categoria contém diamantes de pesos diferentes.

O Random Forest oferece maior precisão, mas é menos interpretável que os modelos
lineares. A importância das variáveis ajuda a explicar suas decisões, porém não deve
ser tratada como prova de causalidade.

## Limitações

- O dataset não informa data da venda, localização, vendedor, marca ou certificado.
- O modelo reproduz os padrões de preço existentes nos dados históricos.
- O desempenho em novos mercados ou períodos pode ser inferior.
- Diamantes muito caros podem apresentar erros absolutos maiores.
- O modelo não substitui a avaliação de um profissional.


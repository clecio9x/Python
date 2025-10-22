# Mini-relatório dos Experimentos

Nome do Aluno: Clécio Teixeira de Oliveira

Gerado em: 2025-10-22 18:33:10 (Horário de Brasília, UTC-3)

## 1. Resumo rápido

- Número de repetições por configuração: 30 (N_run = 30)
- População (GA): 50; Gerações: 500; Torneio k=3; Crossover rate=0.8; Mutação por gene=0.02; Elitismo = 2

## 2. Estatísticas por configuração

Tabela: média e desvio padrão (extraído de results_summary.csv)

| config         |     mean |      std |   n |
|:---------------|---------:|---------:|----:|
| GA_one_point   | 1038     |  4.43342 |  30 |
| GA_two_point   | 1038.33  |  3.92458 |  30 |
| GA_uniform     | 1039.17  |  2.52003 |  30 |
| HC_traditional |  992.833 | 41.7249  |  30 |
| HC_stochastic  |  909.9   | 64.2298  |  30 |

Estatísticas detalhadas a partir de todas as execuções:

| config         |   mean_fitness |   std_fitness |   min |   max |   median |
|:---------------|---------------:|--------------:|------:|------:|---------:|
| GA_one_point   |       1038     |       4.43342 |  1027 |  1042 |   1037   |
| GA_two_point   |       1038.33  |       3.92458 |  1027 |  1042 |   1037   |
| GA_uniform     |       1039.17  |       2.52003 |  1037 |  1042 |   1037   |
| HC_stochastic  |        909.9   |      64.2298  |   757 |  1008 |    932.5 |
| HC_traditional |        992.833 |      41.7249  |   891 |  1042 |   1000.5 |

## 3. Comentários sobre convergência

Veja o gráfico de convergência (média ± desvio por geração):

![Convergência](convergence.png)


## 4. Boxplot comparativo

Boxplot comparando fitness final das configurações:

![Boxplot](boxplot.png)


## 5. Interpretações automáticas (rápidas)

- Melhor média de fitness: **GA_uniform** com média = 1039.17 (std = 2.52)
- Pior média de fitness: **HC_stochastic** com média = 909.90
- Menor variabilidade (std): **GA_uniform** (std = 2.52)
- Maior variabilidade (std): **HC_stochastic** (std = 64.23)

## 6. Arquivos gerados

- results_summary.csv (resumo por configuração)
- results_all_runs.csv (todas as execuções)
- convergence.png
- boxplot.png


## 7. Observações e próximas sugestões

- Se desejar análises estatísticas formais (ANOVA, t-tests, testes não paramétricos), posso adicionar o código e gerar p-values.
- Se quiser que eu gere um PDF final, instale pandoc ou wkhtmltopdf ou posso gerar um HTML mais elaborado.

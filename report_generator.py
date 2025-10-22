# report_generator.py
# Gera um mini-relatório (Markdown + HTML opcional) a partir dos resultados dos experimentos.
#
# Requisitos: pandas, numpy, tabulate, markdown (opcional) -> pip install pandas numpy tabulate markdown
# Uso: python report_generator.py
import os
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

INPUT_DIR = "experiment_outputs"
SUMMARY_CSV = os.path.join(INPUT_DIR, "results_summary.csv")
ALL_RUNS_CSV = os.path.join(INPUT_DIR, "results_all_runs.csv")
CONVERGENCE_IMG = os.path.join(INPUT_DIR, "convergence.png")
BOXPLOT_IMG = os.path.join(INPUT_DIR, "boxplot.png")
OUT_MD = os.path.join(INPUT_DIR, "mini_report.md")
OUT_HTML = os.path.join(INPUT_DIR, "mini_report.html")

def load_data():
    if not os.path.isdir(INPUT_DIR):
        raise FileNotFoundError(f"Pasta '{INPUT_DIR}' não encontrada. Rode o experimento primeiro.")
    if not os.path.exists(ALL_RUNS_CSV) or not os.path.exists(SUMMARY_CSV):
        raise FileNotFoundError("Arquivos CSV não encontrados em 'experiment_outputs'. Certifique-se de rodar experiment_ga_hc.py primeiro.")
    df_summary = pd.read_csv(SUMMARY_CSV)
    df_all = pd.read_csv(ALL_RUNS_CSV)
    return df_summary, df_all

def basic_stats(df_all):
    grouped = df_all.groupby('config')['final_fitness']
    stats = grouped.agg(['mean', 'std', 'min', 'max', 'median']).reset_index()
    stats.rename(columns={'mean':'mean_fitness','std':'std_fitness'}, inplace=True)
    return stats

def make_markdown(df_summary, df_all, stats):
    # Define o fuso horário de Brasília (UTC-3)
    fuso_horario_brasilia = timezone(timedelta(hours=-3))
    now = datetime.now(fuso_horario_brasilia).strftime("%Y-%m-%d %H:%M:%S (Horário de Brasília, UTC-3)")
    md = []
    md.append(f"# Mini-relatório dos Experimentos\n")
    md.append(f"Nome do Aluno: Clécio Teixeira de Oliveira\n")
    md.append(f"Gerado em: {now}\n")
    md.append("## 1. Resumo rápido\n")
    md.append("- Número de repetições por configuração: 30 (N_run = 30)")
    md.append("- População (GA): 50; Gerações: 500; Torneio k=3; Crossover rate=0.8; Mutação por gene=0.02; Elitismo = 2")
    md.append("\n## 2. Estatísticas por configuração\n")
    md.append("Tabela: média e desvio padrão (extraído de results_summary.csv)\n")
    md.append(df_summary.to_markdown(index=False))
    md.append("\nEstatísticas detalhadas a partir de todas as execuções:\n")
    md.append(stats.to_markdown(index=False))
    md.append("\n## 3. Comentários sobre convergência\n")
    if os.path.exists(CONVERGENCE_IMG):
        md.append(f"Veja o gráfico de convergência (média ± desvio por geração):\n\n![Convergência]({os.path.basename(CONVERGENCE_IMG)})\n")
    else:
        md.append("Gráfico de convergência não encontrado.\n")
    md.append("\n## 4. Boxplot comparativo\n")
    if os.path.exists(BOXPLOT_IMG):
        md.append(f"Boxplot comparando fitness final das configurações:\n\n![Boxplot]({os.path.basename(BOXPLOT_IMG)})\n")
    else:
        md.append("Boxplot não encontrado.\n")
    md.append("\n## 5. Interpretações automáticas (rápidas)\n")
    # interpretações simples: quem tem maior média, quem tem menor variabilidade
    best_mean_row = df_summary.loc[df_summary['mean'].idxmax()]
    worst_mean_row = df_summary.loc[df_summary['mean'].idxmin()]
    md.append(f"- Melhor média de fitness: **{best_mean_row['config']}** com média = {best_mean_row['mean']:.2f} (std = {best_mean_row.get('std', np.nan):.2f})")
    md.append(f"- Pior média de fitness: **{worst_mean_row['config']}** com média = {worst_mean_row['mean']:.2f}")
    # variabilidade
    df_summary_sorted_std = df_summary.sort_values(by='std')
    low_var = df_summary_sorted_std.iloc[0]
    high_var = df_summary_sorted_std.iloc[-1]
    md.append(f"- Menor variabilidade (std): **{low_var['config']}** (std = {low_var['std']:.2f})")
    md.append(f"- Maior variabilidade (std): **{high_var['config']}** (std = {high_var['std']:.2f})")
    md.append("\n## 6. Arquivos gerados\n")
    md.append(f"- {os.path.basename(SUMMARY_CSV)} (resumo por configuração)\n- {os.path.basename(ALL_RUNS_CSV)} (todas as execuções)\n- {os.path.basename(CONVERGENCE_IMG)}\n- {os.path.basename(BOXPLOT_IMG)}\n")
    md.append("\n## 7. Observações e próximas sugestões\n")
    md.append("- Se desejar análises estatísticas formais (ANOVA, t-tests, testes não paramétricos), posso adicionar o código e gerar p-values.\n- Se quiser que eu gere um PDF final, instale pandoc ou wkhtmltopdf ou posso gerar um HTML mais elaborado.\n")
    return "\n".join(md)

def save_outputs(md_text):
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md_text)
    # opcional: gerar HTML simples
    try:
        import markdown
        html = markdown.markdown(md_text, extensions=['tables'])
        # colocar imagens com caminho relativo
        html_full = f"<html><body>{html}</body></html>"
        with open(OUT_HTML, "w", encoding="utf-8") as f:
            f.write(html_full)
    except Exception:
        # markdown não instalado: pular geração de HTML
        pass

def main():
    try:
        df_summary, df_all = load_data()
        stats = basic_stats(df_all)
        md = make_markdown(df_summary, df_all, stats)
        save_outputs(md)
        print("Mini-relatório gerado com sucesso:")
        print(f" - Markdown: {OUT_MD}")
        if os.path.exists(OUT_HTML):
            print(f" - HTML:     {OUT_HTML}")
        print("\nAbra o arquivo 'experiment_outputs/mini_report.md' (ou .html) para visualizar.")
    except ImportError as e:
        print(f"\nErro de dependência: {e}")
        print("Parece que uma biblioteca necessária não está instalada. Tente executar:")
        print("pip install pandas numpy tabulate markdown")
    except FileNotFoundError as e:
        print(f"\nErro: {e}")

        

if __name__ == "__main__":
    main()

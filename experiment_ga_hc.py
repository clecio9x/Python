#!/usr/bin/env python3
"""
experiment_ga_hc.py

Roda experimentos comparativos entre 3 configurações de AG (one-point, two-point, uniform)
e Hill Climbing Tradicional / Estocástico.

Uso:
  pip install numpy matplotlib pandas tqdm seaborn
  python experiment_ga_hc.py

Saídas:
  - results_summary.csv  (valores finais por execução)
  - convergence.png      (gráfico de convergência: melhor fitness por geração)
  - boxplot.png          (boxplot comparando final fitness das 5 configurações)
"""

import random
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import trange, tqdm
import os

# ---------------- Configuração experimental ----------------
POP_SIZE = 50
GENERATIONS = 500
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02
ELITISM_K = 2
DIM = 20

N_RUNS = 30
RANDOM_SEED_BASE = 12345  # base seed; cada execução usa seed=base+run_idx

OUTPUT_DIR = "experiment_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- Knapsack ----------------
def _knapsack_constants(dim):
    if dim == 20:
        ganhos = [92, 4, 43, 83, 84, 68, 92, 82, 6, 44, 32, 18, 56, 83, 25, 96, 70, 48, 14, 58]
        pesos  = [44, 46, 90, 72, 91, 40, 75, 35, 8, 54, 78, 40, 77, 15, 61, 17, 75, 29, 75, 63]
        capacidadeMax = 878
        return ganhos, pesos, capacidadeMax
    else:
        raise ValueError("Apenas dim==20 implementado")

def knapsack_fitness(solution, dim=20):
    assert len(solution) == dim
    ganhos, pesos, capacidadeMax = _knapsack_constants(dim)
    ganho_total = 0
    peso_total = 0
    for i, gene in enumerate(solution):
        if gene == 1:
            ganho_total += ganhos[i]
            peso_total += pesos[i]
    eh_valido = peso_total <= capacidadeMax
    if not eh_valido:
        return 0, ganho_total, peso_total, False
    return ganho_total, ganho_total, peso_total, True  # fitness, ganho_total, peso_total, valido

# ---------------- Inicialização ----------------
def init_population(pop_size, dim):
    return [[1 if random.random() < 0.5 else 0 for _ in range(dim)] for _ in range(pop_size)]

# ---------------- Seleção torneio ----------------
def tournament_selection(population, fitnesses, k=TOURNAMENT_SIZE):
    idxs = random.sample(range(len(population)), k)
    best = idxs[0]
    for i in idxs[1:]:
        if fitnesses[i] > fitnesses[best]:
            best = i
    return copy.deepcopy(population[best])

# ---------------- Crossover variantes ----------------
def crossover_one_point(p1, p2):
    dim = len(p1)
    pt = random.randint(1, dim-1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]

def crossover_two_point(p1, p2):
    dim = len(p1)
    p1_idx = random.randint(1, dim-2)
    p2_idx = random.randint(p1_idx+1, dim-1)
    c1 = p1[:p1_idx] + p2[p1_idx:p2_idx] + p1[p2_idx:]
    c2 = p2[:p1_idx] + p1[p1_idx:p2_idx] + p2[p2_idx:]
    return c1, c2

def crossover_uniform(p1, p2):
    dim = len(p1)
    c1 = []
    c2 = []
    for i in range(dim):
        if random.random() < 0.5:
            c1.append(p1[i]); c2.append(p2[i])
        else:
            c1.append(p2[i]); c2.append(p1[i])
    return c1, c2

def apply_crossover_forced(p1, p2, style, rate=CROSSOVER_RATE):
    if random.random() > rate:
        return copy.deepcopy(p1), copy.deepcopy(p2)
    if style == 'one':
        return crossover_one_point(p1, p2)
    elif style == 'two':
        return crossover_two_point(p1, p2)
    elif style == 'uniform':
        return crossover_uniform(p1, p2)
    else:
        raise ValueError("style must be 'one','two' or 'uniform'")

# ---------------- Mutação ----------------
def mutate(individual, mutation_rate=MUTATION_RATE):
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            individual[i] = 1 - individual[i]
    return individual

# ---------------- Avaliação população ----------------
def evaluate_population(population):
    fitnesses = []
    details = []
    for ind in population:
        fitness, ganho, peso, valido = knapsack_fitness(ind, DIM)
        fitnesses.append(fitness)
        details.append((ganho, peso, valido))
    return fitnesses, details

# ---------------- GA runner (forçado a um tipo de crossover) ----------------
def run_ga_forced(crossover_style, seed=None, verbose=False):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    population = init_population(POP_SIZE, DIM)
    history_best = []
    for gen in range(1, GENERATIONS+1):
        fitnesses, _ = evaluate_population(population)
        # registrar melhor
        history_best.append(max(fitnesses))
        # elitismo
        idx_sorted = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
        elites = [copy.deepcopy(population[i]) for i in idx_sorted[:ELITISM_K]]
        new_pop = [e for e in elites]
        # gerar filhos
        while len(new_pop) < POP_SIZE:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            c1, c2 = apply_crossover_forced(p1, p2, crossover_style, CROSSOVER_RATE)
            c1 = mutate(c1, MUTATION_RATE)
            c2 = mutate(c2, MUTATION_RATE)
            new_pop.append(c1)
            if len(new_pop) < POP_SIZE:
                new_pop.append(c2)
        population = new_pop
    # avaliação final
    final_fitnesses, final_details = evaluate_population(population)
    best_idx = int(np.argmax(final_fitnesses))
    best_ind = population[best_idx]
    best_f, ganho, peso, valido = knapsack_fitness(best_ind, DIM)
    return {
        'best_fitness': best_f,
        'best_solution': best_ind,
        'history_best': history_best
    }

# ---------------- Hill Climbing ----------------
def hill_climbing_traditional(seed=None, max_evals=POP_SIZE*GENERATIONS):
    if seed is not None:
        random.seed(seed)
    # inicia solução aleatória
    current = [1 if random.random() < 0.5 else 0 for _ in range(DIM)]
    current_f, _, _, _ = knapsack_fitness(current, DIM)
    best_f = current_f
    evals = 1
    # para permitir comparação por geração, vamos registrar o best a cada bloco de POP_SIZE avaliações
    record_every = POP_SIZE
    records = [best_f]  # after 0 block
    # tradicional: steepest-ascent: em cada iteração avalia todos vizinhos Hamming-1 e escolhe o melhor
    while evals < max_evals:
        # gerar todos vizinhos (1-bit flip)
        neighbors = []
        neighbor_best = None
        neighbor_best_f = -1
        for i in range(DIM):
            nb = current.copy()
            nb[i] = 1 - nb[i]
            f, _, _, _ = knapsack_fitness(nb, DIM)
            evals += 1
            if f > neighbor_best_f:
                neighbor_best_f = f
                neighbor_best = nb
            if evals >= max_evals:
                break
        # se encontramos melhor vizinho, movemos
        if neighbor_best_f > current_f:
            current = neighbor_best
            current_f = neighbor_best_f
            if current_f > best_f:
                best_f = current_f
        else:
            # nenhum vizinho melhor -> fim (óptimo local)
            # mas podemos optar por reiniciar - aqui vamos terminar
            break
        # registro periódicos
        if evals % record_every == 0 or evals >= max_evals:
            records.append(best_f)
    # guarantee records length == GENERATIONS+1 by padding last value
    # convert records to length = GENERATIONS: we recorded per POP_SIZE evals -> len should be <= GENERATIONS
    # pad with last value
    while len(records) < GENERATIONS:
        records.append(records[-1])
    records = records[:GENERATIONS]
    return {'best_fitness': best_f, 'history_best': records}

def hill_climbing_stochastic(seed=None, max_evals=POP_SIZE*GENERATIONS):
    if seed is not None:
        random.seed(seed)
    current = [1 if random.random() < 0.5 else 0 for _ in range(DIM)]
    current_f, _, _, _ = knapsack_fitness(current, DIM)
    best_f = current_f
    evals = 1
    record_every = POP_SIZE
    records = [best_f]
    while evals < max_evals:
        # escolhe vizinho aleatório
        i = random.randrange(DIM)
        nb = current.copy()
        nb[i] = 1 - nb[i]
        f, _, _, _ = knapsack_fitness(nb, DIM)
        evals += 1
        if f > current_f:
            current = nb
            current_f = f
            if current_f > best_f:
                best_f = current_f
        if evals % record_every == 0 or evals >= max_evals:
            records.append(best_f)
    while len(records) < GENERATIONS:
        records.append(records[-1])
    records = records[:GENERATIONS]
    return {'best_fitness': best_f, 'history_best': records}

# ---------------- Experimento ----------------
def run_experiments():
    configs = {
        'GA_one_point': {'type': 'ga', 'style': 'one'},
        'GA_two_point': {'type': 'ga', 'style': 'two'},
        'GA_uniform': {'type': 'ga', 'style': 'uniform'},
        'HC_traditional': {'type': 'hc_traditional'},
        'HC_stochastic': {'type': 'hc_stochastic'}
    }

    # espaço para resultados
    all_results = {k: [] for k in configs.keys()}
    history_store = {k: [] for k in configs.keys()}  # cada entry: history list length GENERATIONS

    total_tasks = N_RUNS * len(configs)
    pbar = tqdm(total=total_tasks, desc="Executando experimentos")

    for cfg_name, cfg in configs.items():
        for run in range(N_RUNS):
            seed = RANDOM_SEED_BASE + run
            if cfg['type'] == 'ga':
                r = run_ga_forced(cfg['style'], seed=seed, verbose=False)
                best_f = r['best_fitness']
                hist = r['history_best']
            elif cfg['type'] == 'hc_traditional':
                r = hill_climbing_traditional(seed=seed, max_evals=POP_SIZE*GENERATIONS)
                best_f = r['best_fitness']
                hist = r['history_best']
            elif cfg['type'] == 'hc_stochastic':
                r = hill_climbing_stochastic(seed=seed, max_evals=POP_SIZE*GENERATIONS)
                best_f = r['best_fitness']
                hist = r['history_best']
            else:
                raise ValueError("Unknown config type")
            all_results[cfg_name].append(best_f)
            history_store[cfg_name].append(hist)
            pbar.update(1)
    pbar.close()
    return all_results, history_store

# ---------------- Estatísticas e plots ----------------
def summarize_and_plot(all_results, history_store):
    # estatísticas
    summary_rows = []
    for cfg, vals in all_results.items():
        vals_arr = np.array(vals)
        mean = float(np.mean(vals_arr))
        std = float(np.std(vals_arr, ddof=1))
        summary_rows.append({'config': cfg, 'mean': mean, 'std': std, 'n': len(vals)})
        print(f"{cfg}: mean={mean:.3f}, std={std:.3f}, n={len(vals)}")
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "results_summary.csv"), index=False)

    # Convergência: calcular média e std por geração para cada config
    plt.figure(figsize=(10,6))
    for cfg, histories in history_store.items():
        arr = np.array(histories)  # shape (N_RUNS, GENERATIONS)
        mean_per_gen = np.mean(arr, axis=0)
        std_per_gen = np.std(arr, axis=0, ddof=1)
        gens = np.arange(1, GENERATIONS+1)
        plt.plot(gens, mean_per_gen, label=cfg)
        plt.fill_between(gens, mean_per_gen - std_per_gen, mean_per_gen + std_per_gen, alpha=0.15)
    plt.xlabel("Geração (ou bloco de avaliações para HC)")
    plt.ylabel("Melhor fitness (média ± std)")
    plt.title("Convergência média por configuração")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "convergence.png"), dpi=200)
    plt.close()

    # Boxplot comparativo usando final fitnesses
    plt.figure(figsize=(10,6))
    data = []
    labels = []
    for cfg, vals in all_results.items():
        data.append(vals)
        labels.append(cfg)
    sns.boxplot(data=data)
    plt.xticks(range(len(labels)), labels, rotation=20)
    plt.ylabel("Fitness final (ganho)")
    plt.title("Boxplot comparativo das configurações (30 repetições)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplot.png"), dpi=200)
    plt.close()

    # Também salvar todos os dados brutos em CSV (uma linha por execução)
    records = []
    for cfg, vals in all_results.items():
        for run_idx, v in enumerate(vals):
            records.append({'config': cfg, 'run': run_idx, 'final_fitness': v})
    df_all = pd.DataFrame(records)
    df_all.to_csv(os.path.join(OUTPUT_DIR, "results_all_runs.csv"), index=False)

    print("Arquivos salvos em:", OUTPUT_DIR)
    print(" - results_summary.csv")
    print(" - results_all_runs.csv")
    print(" - convergence.png")
    print(" - boxplot.png")

# ---------------- Main ----------------
if __name__ == "__main__":
    print("Iniciando experimentos: 30 runs por configuração...")
    all_results, history_store = run_experiments()
    summarize_and_plot(all_results, history_store)
    print("Experimentos finalizados. Veja os arquivos em", OUTPUT_DIR)
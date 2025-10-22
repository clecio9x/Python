# Algoritmo Genético para o knapsack conforme especificações do usuário
# População: 50, Gerações: 500, Seleção: Torneio(3),
# Crossover: 1-point, 2-point, uniforme (taxa 0.8),
# Mutação: bit-flip (taxa 0.02 por gene), Elitismo: 2

import random
import copy

# ---------- Constantes / Configuração ----------
POP_SIZE = 50
GENERATIONS = 500
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8    # probabilidade de aplicar crossover
MUTATION_RATE = 0.02    # probabilidade por gene
ELITISM_K = 2
DIM = 20                # dimensão do problema (nº de itens)
RANDOM_SEED = None      # defina int para reprodutibilidade, ou None

# ---------- Knapsack constants e avaliação ----------
def _knapsack_constants(dim):
    ganhos = []
    pesos = []
    capacidadeMax = 0

    if dim == 20:
        ganhos = [92, 4, 43, 83, 84, 68, 92, 82, 6, 44, 32, 18, 56, 83, 25, 96, 70, 48, 14, 58]
        pesos  = [44, 46, 90, 72, 91, 40, 75, 35, 8, 54, 78, 40, 77, 15, 61, 17, 75, 29, 75, 63]
        capacidadeMax = 878
    else:
        raise ValueError("Apenas dim==20 está implementado neste conjunto de constantes.")
    return ganhos, pesos, capacidadeMax

def knapsack_fitness(solution, dim=20):
    """Retorna (ganho_total, peso_total, eh_valido). Fitness será ganho_total se válido, senão 0."""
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

# ---------- Inicialização ----------
def init_population(pop_size, dim):
    population = []
    for _ in range(pop_size):
        # inicialização aleatória binária
        ind = [1 if random.random() < 0.5 else 0 for _ in range(dim)]
        population.append(ind)
    return population

# ---------- Seleção: Torneio ----------
def tournament_selection(population, fitnesses, k=TOURNAMENT_SIZE):
    # fitnesses correspondente a population (lista de números)
    selected_idx = random.sample(range(len(population)), k)
    best = selected_idx[0]
    for idx in selected_idx[1:]:
        if fitnesses[idx] > fitnesses[best]:
            best = idx
    return copy.deepcopy(population[best])

# ---------- Crossover ----------
def crossover_one_point(parent1, parent2):
    dim = len(parent1)
    point = random.randint(1, dim - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

def crossover_two_point(parent1, parent2):
    dim = len(parent1)
    p1 = random.randint(1, dim - 2)
    p2 = random.randint(p1 + 1, dim - 1)
    child1 = parent1[:p1] + parent2[p1:p2] + parent1[p2:]
    child2 = parent2[:p1] + parent1[p1:p2] + parent2[p2:]
    return child1, child2

def crossover_uniform(parent1, parent2):
    dim = len(parent1)
    child1 = []
    child2 = []
    for i in range(dim):
        if random.random() < 0.5:
            child1.append(parent1[i])
            child2.append(parent2[i])
        else:
            child1.append(parent2[i])
            child2.append(parent1[i])
    return child1, child2

def apply_crossover(parent1, parent2, rate=CROSSOVER_RATE):
    if random.random() > rate:
        # sem crossover: filhos são cópias
        return copy.deepcopy(parent1), copy.deepcopy(parent2)
    # escolher aleatoriamente entre os três tipos
    choice = random.choice(['one', 'two', 'uniform'])
    if choice == 'one':
        return crossover_one_point(parent1, parent2)
    elif choice == 'two':
        return crossover_two_point(parent1, parent2)
    else:
        return crossover_uniform(parent1, parent2)

# ---------- Mutação: Bit-flip ----------
def mutate(individual, mutation_rate=MUTATION_RATE):
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            individual[i] = 1 - individual[i]
    return individual

# ---------- Utilitários ----------
def evaluate_population(population, dim=20):
    fitnesses = []
    detalhes = []
    for ind in population:
        fitness, ganho_total, peso_total, valido = knapsack_fitness(ind, dim)
        fitnesses.append(fitness)
        detalhes.append({'ganho': ganho_total, 'peso': peso_total, 'valido': valido})
    return fitnesses, detalhes

# ---------- Execução do GA ----------
def run_ga(pop_size=POP_SIZE, generations=GENERATIONS, dim=DIM, verbose=True, seed=RANDOM_SEED):
    if seed is not None:
        random.seed(seed)
    population = init_population(pop_size, dim)
    best_overall = None
    best_overall_fitness = -1
    history = []

    for gen in range(1, generations + 1):
        fitnesses, detalhes = evaluate_population(population, dim)
        # manter elitismo: pegar os ELITISM_K melhores
        idx_sorted = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
        elites = [copy.deepcopy(population[i]) for i in idx_sorted[:ELITISM_K]]

        # atualiza melhor global
        if fitnesses[idx_sorted[0]] > best_overall_fitness:
            best_overall_fitness = fitnesses[idx_sorted[0]]
            best_overall = copy.deepcopy(population[idx_sorted[0]])
            best_details = detalhes[idx_sorted[0]]

        # guarda histórico para análise
        max_f = max(fitnesses)
        avg_f = sum(fitnesses) / len(fitnesses)
        history.append({'gen': gen, 'max': max_f, 'avg': avg_f})

        # verbose parcial
        if verbose and (gen % 50 == 0 or gen == 1 or gen == generations):
            print(f"Gen {gen:03d} -> max fitness: {max_f}, avg fitness: {avg_f:.2f}")

        # gerar nova população
        new_population = []
        # preserva elites
        for e in elites:
            new_population.append(e)

        # preenche o restante
        while len(new_population) < pop_size:
            # seleção de pais
            parent1 = tournament_selection(population, fitnesses, TOURNAMENT_SIZE)
            parent2 = tournament_selection(population, fitnesses, TOURNAMENT_SIZE)
            # crossover
            child1, child2 = apply_crossover(parent1, parent2, CROSSOVER_RATE)
            # mutação
            child1 = mutate(child1, MUTATION_RATE)
            child2 = mutate(child2, MUTATION_RATE)
            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

    # Avalia o melhor final com detalhes
    final_fitnesses, final_detalhes = evaluate_population(population, dim)
    final_idx_sorted = sorted(range(len(population)), key=lambda i: final_fitnesses[i], reverse=True)
    best_final_idx = final_idx_sorted[0]
    best_solution = population[best_final_idx]
    best_fit, ganho_total, peso_total, valido = knapsack_fitness(best_solution, dim)

    # Retorna resultados
    result = {
        'best_solution': best_solution,
        'fitness': best_fit,
        'ganho_total': ganho_total,
        'peso_total': peso_total,
        'valido': valido,
        'history': history
    }

    if verbose:
        print("\nMelhor solução encontrada:")
        print("Solução (vetor):", best_solution)
        print("Fitness (ganho):", best_fit)
        print("Ganho total:", ganho_total)
        print("Peso total:", peso_total)
        print("É válido?", valido)

    return result

# ---------- Execução se chamado como script ----------
if __name__ == "__main__":
    # Exemplo de uso: roda o GA com as configurações acima
    # Você pode ajustar RANDOM_SEED para replicabilidade.
    res = run_ga(verbose=True, seed=RANDOM_SEED)

    # Exibe detalhes do melhor indivíduo usando a função knapsack para reproduzir a saída do enunciado
    print("\nChamando a função knapsack para imprimir detalhes conforme enunciado:")
    sample_solution = res['best_solution']
    ganho_total, ganho_total_dup, peso_total, valido = knapsack_fitness(sample_solution, DIM)
    print("Ganho total:", ganho_total)
    print("Peso total:", peso_total)
    print("É válido?", valido)
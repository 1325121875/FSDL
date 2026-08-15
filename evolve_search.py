import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path


SEARCH_SPACE = {
    'lr': ('float_log', 1e-3, 1e-1),
    'margin': ('float', 0.2, 0.6),
    'use_lfaa': ('bool',),
    'use_odd_branch': ('bool',),
    'odd_dim': ('choice', [64, 128, 256, 512]),
    'odd_alpha': ('float', 0.1, 0.5),
    'odd_fusion_type': ('choice', ['add', 'concat', 'gated_add']),
    'odd_conf_position': ('choice', ['none', 'before_proj', 'after_proj', 'before_fusion']),
    'odd_use_attention': ('bool',),
    'odd_use_skip': ('bool',),
}


def sample_value(spec):
    kind = spec[0]
    if kind == 'float':
        return round(random.uniform(spec[1], spec[2]), 4)
    if kind == 'float_log':
        return round(10 ** random.uniform(math.log10(spec[1]), math.log10(spec[2])), 6)
    if kind == 'bool':
        return random.choice([True, False])
    if kind == 'choice':
        return random.choice(spec[1])
    raise ValueError(f'Unsupported search space kind: {kind}')


def sample_individual():
    return {name: sample_value(spec) for name, spec in SEARCH_SPACE.items()}


def mutate_value(name, current):
    spec = SEARCH_SPACE[name]
    new_value = current
    while new_value == current:
        new_value = sample_value(spec)
    return new_value


def mutate(individual, mutation_rate=0.2):
    child = copy.deepcopy(individual)
    for name in SEARCH_SPACE.keys():
        if random.random() < mutation_rate:
            child[name] = mutate_value(name, child[name])
    return child


def crossover(parent_a, parent_b):
    child = {}
    for key in SEARCH_SPACE.keys():
        child[key] = parent_a[key] if random.random() < 0.5 else parent_b[key]
    return child


def individual_key(individual):
    return json.dumps(individual, sort_keys=True, ensure_ascii=True)


def individual_to_cmd(individual, args, run_dir):
    model_dir = run_dir / 'models'
    log_dir = run_dir / 'logs'
    vis_dir = run_dir / 'vis'
    result_json = run_dir / 'result.json'
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, 'train.py',
        '--dataset', args.dataset,
        '--arch', args.arch,
        '--method', args.method,
        '--gpu', args.gpu,
        '--seed', str(args.seed),
        '--workers', str(args.workers),
        '--batch-size', str(args.batch_size),
        '--num_pos', str(args.num_pos),
        '--test-batch', str(args.test_batch),
        '--max-epoch', str(args.eval_epochs),
        '--eval-interval', str(args.eval_interval),
        '--model_path', str(model_dir) + os.sep,
        '--log_path', str(log_dir) + os.sep,
        '--vis_log_path', str(vis_dir) + os.sep,
        '--search-output', str(result_json),
        '--search-mode',
        '--lr', str(individual['lr']),
        '--margin', str(individual['margin']),
        '--odd-dim', str(individual['odd_dim']),
        '--odd-alpha', str(individual['odd_alpha']),
        '--odd-fusion-type', individual['odd_fusion_type'],
        '--odd-conf-position', individual['odd_conf_position'],
    ]

    cmd += ['--lfaa'] if individual['use_lfaa'] else ['--no-lfaa']
    cmd += ['--use-odd-branch'] if individual['use_odd_branch'] else ['--no-use-odd-branch']
    cmd += ['--odd-attention'] if individual['odd_use_attention'] else ['--no-odd-attention']
    cmd += ['--odd-skip'] if individual['odd_use_skip'] else ['--no-odd-skip']

    if args.odd_seed_csv:
        cmd += ['--odd-seed-csv', args.odd_seed_csv]
    if args.resume:
        cmd += ['--resume', args.resume]

    return cmd, result_json


def evaluate_individual(individual, args, run_index, cache):
    key = individual_key(individual)
    if key in cache:
        return cache[key]

    run_dir = Path(args.output_dir) / f'run_{run_index:03d}'
    cmd, result_json = individual_to_cmd(individual, args, run_dir)
    print(f'[Search] evaluating run_{run_index:03d}: {individual}', flush=True)
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        result = {
            'fitness': -1e9,
            'best_rank1': 0.0,
            'best_map': 0.0,
            'best_minp': 0.0,
            'best_metric': 'FAIL',
            'best_epoch': -1,
            'config': individual,
        }
    else:
        with open(result_json, 'r', encoding='utf-8') as f:
            result = json.load(f)
    cache[key] = result
    return result


def select_elites(population, scored, elite_count):
    paired = list(zip(population, scored))
    paired.sort(key=lambda x: x[1]['fitness'], reverse=True)
    elites = [copy.deepcopy(ind) for ind, _ in paired[:elite_count]]
    return elites, paired


def main():
    parser = argparse.ArgumentParser(description='Simple genetic search for DN348 odd-module structure.')
    parser.add_argument('--dataset', default='dn348')
    parser.add_argument('--arch', default='resnet50')
    parser.add_argument('--method', default='agw')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--workers', default=0, type=int)
    parser.add_argument('--batch-size', dest='batch_size', default=2, type=int)
    parser.add_argument('--num-pos', dest='num_pos', default=4, type=int)
    parser.add_argument('--test-batch', dest='test_batch', default=64, type=int)
    parser.add_argument('--population-size', default=6, type=int)
    parser.add_argument('--generations', default=3, type=int)
    parser.add_argument('--elite-count', default=2, type=int)
    parser.add_argument('--mutation-rate', default=0.2, type=float)
    parser.add_argument('--eval-epochs', default=20, type=int)
    parser.add_argument('--eval-interval', default=10, type=int)
    parser.add_argument('--resume', default='', help='optional checkpoint for warm-starting each candidate')
    parser.add_argument('--odd-seed-csv', default='', help='optional odd-seed csv passed to train.py')
    parser.add_argument('--output-dir', default='search_runs', help='directory for search artifacts')
    args = parser.parse_args()

    random.seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    population = [sample_individual() for _ in range(args.population_size)]
    cache = {}
    best_overall = None
    run_index = 0

    for gen in range(args.generations):
        print(f'\n[Search] generation {gen}', flush=True)
        scored = []
        for individual in population:
            run_index += 1
            result = evaluate_individual(individual, args, run_index, cache)
            scored.append(result)

        elites, paired = select_elites(population, scored, min(args.elite_count, len(population)))
        gen_best_ind, gen_best_result = paired[0]
        if best_overall is None or gen_best_result['fitness'] > best_overall['result']['fitness']:
            best_overall = {
                'generation': gen,
                'individual': copy.deepcopy(gen_best_ind),
                'result': copy.deepcopy(gen_best_result),
            }

        print('[Search] generation best:', gen_best_result, flush=True)
        print('[Search] generation best config:', gen_best_ind, flush=True)

        next_population = elites[:]
        while len(next_population) < args.population_size:
            parent_a = random.choice(elites)
            parent_b = random.choice(population)
            child = crossover(parent_a, parent_b)
            child = mutate(child, mutation_rate=args.mutation_rate)
            next_population.append(child)
        population = next_population

    summary_path = Path(args.output_dir) / 'search_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(best_overall, f, indent=2)
    print('\n[Search] overall best saved to', summary_path, flush=True)
    print('[Search] overall best config:', best_overall['individual'], flush=True)
    print('[Search] overall best result:', best_overall['result'], flush=True)


if __name__ == '__main__':
    main()

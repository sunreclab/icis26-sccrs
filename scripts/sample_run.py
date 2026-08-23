"""Pilot sampling run: sample N dialogues per test set, run every method on
the same sample, evaluate and print a side-by-side comparison ('*' = best).

Everything is saved under save_sample{N}/ (dialogues, per-method result
JSONs and comparison tables), separate from full-experiment folders.

Usage:
  python scripts/sample_run.py                      # 50 dialogues x 2 datasets x 4 methods
  python scripts/sample_run.py --limit 10           # quick sanity run
  python scripts/sample_run.py --methods sccrs macrs --backend deepseek

SCCRS banks: each dataset auto-resolves its OWN bank at exp/{kg_dataset}_bank.jsonl
(warm up with exp_bank.py); --bank_file forces one bank for all datasets.
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.data as data_mod
from core import config
from methods import METHOD_NAMES
from scripts.evaluate import evaluate
from scripts.simulate import run as run_simulation

DEFAULT_LIMIT = 50
KEY_METRICS = ['recall@1', 'recall@3', 'recall@5',
               'hit_rate@1', 'hit_rate@3', 'hit_rate@5',
               'success_rate@5', 'success_rate@10', 'success_rate@15',
               'average_turns', 'average_turns_all']


def sample_dialog_ids(data_root, dataset, limit, seed):
    """Randomly pick `limit` dialogue ids from the dataset test split."""
    rng = random.Random(seed)
    dialog_ids = sorted(data_mod.load_dialogs(data_root, dataset).keys())
    if limit and len(dialog_ids) > limit:
        dialog_ids = sorted(rng.sample(dialog_ids, limit))
    return dialog_ids


def resolve_bank_file(args, dataset):
    """Per-dataset experience bank: explicit --bank_file > exp/{kg}_bank.jsonl."""
    if args.bank_file:
        return args.bank_file
    candidate = os.path.join(args.bank_dir,
                             f'{config.DATASETS[dataset]}_bank.jsonl')
    return candidate if os.path.exists(candidate) else None


def simulate_method(method_name, args, dataset, dialog_ids, save_root):
    """Run the standard protocol for one method on the pre-sampled dialogues."""
    save_dir = os.path.join(save_root, 'chat', method_name, dataset)
    os.makedirs(save_dir, exist_ok=True)
    bank_file = resolve_bank_file(args, dataset)
    if bank_file:
        print(f'[bank] {dataset}: {bank_file}')
    elif method_name.startswith('sccrs'):
        print(f'[bank] {dataset}: none (warm one up with exp_bank.py --dataset {dataset})')

    # reuse simulate.run with the sample pinned: patch the module-level
    # dialog loader so only the pre-sampled dialogues are processed
    import scripts.simulate as sim_mod
    original_load = sim_mod.data_mod.load_dialogs

    def load_sampled(data_root, ds):
        full = original_load(data_root, ds)
        return {did: full[did] for did in dialog_ids if did in full}

    sim_args = argparse.Namespace(
        dataset=dataset, method=method_name, turn_num=args.turn_num,
        backend=args.backend, model=args.model,
        sim_backend=args.sim_backend, sim_model=args.sim_model,
        seeker_role_guard=args.seeker_role_guard,
        think=args.think,
        data_root=args.data_root, save_dir=save_dir,
        limit=None, seed=args.seed,
        exp_k=args.exp_k, exp_file=args.exp_file,
        bank_file=bank_file, bank_k=args.bank_k,
        sccrs_no_sa=args.sccrs_no_sa, sccrs_no_er=args.sccrs_no_er,
        sccrs_session_cap=args.sccrs_session_cap, max_turns=args.turn_num,
        extract_entities=args.extract_entities)

    sim_mod.data_mod.load_dialogs = load_sampled
    try:
        run_simulation(sim_args)
    finally:
        sim_mod.data_mod.load_dialogs = original_load
    return save_dir


def format_value(v):
    return f'{v:.4f}' if isinstance(v, float) else str(v)


def print_comparison(dataset, reports, out_path=None):
    """One table per dataset: rows = metrics, columns = methods; '*' = best."""
    methods = list(reports.keys())
    print(f'\n{"=" * 70}\n{dataset}  (dialogues: '
          f'{reports[methods[0]].get("n_dialogs", "?")})\n{"=" * 70}')

    widths = {m: max(len(m), 8) for m in methods}
    header = f'{"metric":>18} | ' + ' | '.join(m.rjust(widths[m]) for m in methods)
    print(header)
    print('-' * len(header))

    lines = [header, '-' * len(header)]
    for metric in KEY_METRICS:
        values = {m: reports[m].get(metric) for m in methods}
        numeric = {m: v for m, v in values.items()
                   if isinstance(v, (int, float)) and not math.isnan(v)}
        best = None
        if numeric:
            if metric == 'average_turns':      # lower is better (successful only)
                best = min(numeric, key=numeric.get)
            elif metric != 'average_turns_all':
                best = max(numeric, key=numeric.get)
        cells = []
        for m in methods:
            v = values[m]
            text = format_value(v) if v is not None else '-'
            if m == best:
                text += '*'
            cells.append(text.rjust(widths[m]))
        row = f'{metric:>18} | ' + ' | '.join(cells)
        print(row)
        lines.append(row)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Pilot sampling run + comparison')
    parser.add_argument('--limit', type=int, default=DEFAULT_LIMIT,
                        help=f'dialogues sampled per dataset (default {DEFAULT_LIMIT})')
    parser.add_argument('--datasets', nargs='+', default=list(config.DATASETS),
                        choices=list(config.DATASETS))
    parser.add_argument('--methods', nargs='+', default=METHOD_NAMES,
                        choices=METHOD_NAMES)
    parser.add_argument('--turn_num', type=int, default=config.MAX_TURNS)
    parser.add_argument('--backend', type=str, default=config.DEFAULT_BACKEND,
                        choices=list(config.BACKENDS))
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--sim_backend', type=str, default=None,
                        choices=list(config.BACKENDS))
    parser.add_argument('--sim_model', type=str, default=None)
    parser.add_argument('--seeker_role_guard',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='append the NON-official ROLE_GUARD role-boundary rules '
                             'to the seeker prompt (default on); use '
                             '--no-seeker_role_guard for a strict official '
                             'reproduction / ablation')
    parser.add_argument('--think',
                        action=argparse.BooleanOptionalAction,
                        default=config.BACKENDS[config.DEFAULT_BACKEND].get('think', False),
                        help='enable reasoning-model thinking (default off)')
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT)
    parser.add_argument('--seed', type=int, default=config.SEED)
    parser.add_argument('--extract_entities', action='store_true')
    parser.add_argument('--exp_k', type=int, default=0)
    parser.add_argument('--exp_file', type=str, default=None)
    parser.add_argument('--bank_file', type=str, default=None,
                        help='force ONE experience bank for every dataset; if omitted, '
                             'each dataset auto-resolves its own bank at '
                             '{bank_dir}/{kg_dataset}_bank.jsonl (exp_bank.py naming)')
    parser.add_argument('--bank_dir', type=str, default='exp',
                        help='directory scanned for per-dataset banks (default exp/)')
    parser.add_argument('--bank_k', type=int, default=3)
    parser.add_argument('--sccrs_no_sa', action='store_true')
    parser.add_argument('--sccrs_no_er', action='store_true')
    parser.add_argument('--sccrs_session_cap', type=int, default=500)
    args = parser.parse_args()

    save_root = f'save_sample{args.limit}'

    # 1. sample once per dataset (shared by all methods)
    samples = {}
    for dataset in args.datasets:
        samples[dataset] = sample_dialog_ids(args.data_root, dataset,
                                             args.limit, args.seed)
        print(f'[sample] {dataset}: {len(samples[dataset])} dialogues')
    os.makedirs(save_root, exist_ok=True)
    with open(os.path.join(save_root, 'sampled_dialogs.json'), 'w',
              encoding='utf-8') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    # 2. run every method on the shared samples (resume-capable)
    for dataset in args.datasets:
        for method_name in args.methods:
            print(f'\n>>> [{method_name} / {dataset}]')
            simulate_method(method_name, args, dataset, samples[dataset], save_root)

    # 3. evaluate and compare
    for dataset in args.datasets:
        with open(os.path.join(args.data_root, config.DATASETS[dataset],
                               'entity2id.json'), encoding='utf-8') as f:
            entity2id = json.load(f)
        reports = {}
        for method_name in args.methods:
            save_path = os.path.join(save_root, 'chat', method_name, dataset)
            if not os.path.isdir(save_path) or not os.listdir(save_path):
                continue
            report = evaluate(save_path, entity2id, args.turn_num)
            report['n_dialogs'] = len(os.listdir(save_path))
            reports[method_name] = report

            result_dir = os.path.join(save_root, 'result', method_name)
            os.makedirs(result_dir, exist_ok=True)
            with open(os.path.join(result_dir, f'{dataset}.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

        if reports:
            print_comparison(dataset, reports,
                             os.path.join(save_root, 'result', f'comparison_{dataset}.txt'))

    print(f'\nAll pilot results saved under {save_root}/')


if __name__ == '__main__':
    main()

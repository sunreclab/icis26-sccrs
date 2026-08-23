"""Compute metrics from simulated dialogues (official Rec_eval.py analog).

Scans ``save_{turn_num}/chat/{method}/{dataset}/*.json`` and reports recall@k,
hit_rate@k, success_rate@k, average_turns.

Usage:
  python scripts/evaluate.py --turn_num 15 --dataset redial_eval --method macrs
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from core import config
from core.metrics import DialogMetric, RecMetric


def success_turn_of(dialog):
    """1-based ordinal position of the assistant entry that achieved success."""
    assistant_count = 0
    for entry in dialog['context']:
        if not isinstance(entry, dict):
            continue
        if entry.get('role') == 'assistant':
            assistant_count += 1
            if 'rec_items' in entry and entry.get('rec_success'):
                return assistant_count
    return None


def turns_of(dialog):
    """Number of turns actually executed (one turn = one assistant reply,
    seed-context replies included)."""
    return sum(1 for entry in dialog['context']
               if isinstance(entry, dict) and entry.get('role') == 'assistant')


def evaluate(save_path, entity2id, turn_num):
    rec_metric = RecMetric(k_list=(1, 3, 5))
    dialog_metric = DialogMetric(turn_thresholds=(5, 10, 15))

    path_list = sorted(os.listdir(save_path))
    for path in tqdm(path_list, desc=os.path.basename(save_path)):
        with open(os.path.join(save_path, path), encoding='utf-8') as f:
            data = json.load(f)

        dialog = data['simulator_dialog']
        rec_labels = [entity2id[r] for r in data['rec'] if r in entity2id]

        # final recommendation ranking (official: last turn with rec_items)
        rec_items = []
        for entry in dialog['context'][::-1]:
            if isinstance(entry, dict) and 'rec_items' in entry:
                rec_items = entry['rec_items']
                break
        rec_metric.evaluate(rec_items, rec_labels)
        dialog_metric.evaluate(success_turn_of(dialog), turns_of(dialog))

    report = {}
    report.update(rec_metric.report())
    report.update(dialog_metric.report())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--turn_num', type=int, default=config.MAX_TURNS)
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(config.DATASETS) + [None])
    parser.add_argument('--method', type=str, default=None)
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT)
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else list(config.DATASETS)
    for dataset in datasets:
        kg_dataset = config.DATASETS[dataset]
        with open(os.path.join(args.data_root, kg_dataset, 'entity2id.json'),
                  encoding='utf-8') as f:
            entity2id = json.load(f)

        chat_root = os.path.join(f'save_{args.turn_num}', 'chat')
        if not os.path.isdir(chat_root):
            print(f'no simulations found under {chat_root}')
            continue
        methods = [args.method] if args.method else sorted(
            m for m in os.listdir(chat_root) if os.path.isdir(os.path.join(chat_root, m, dataset)))

        for method in methods:
            save_path = os.path.join(chat_root, method, dataset)
            if not os.path.isdir(save_path) or not os.listdir(save_path):
                continue
            report = evaluate(save_path, entity2id, args.turn_num)
            print(f'\n=== turn_num={args.turn_num} method={method} dataset={dataset} ===')
            for k, v in report.items():
                print(f'{k:>18}: {v:.4f}' if isinstance(v, float) else f'{k:>18}: {v}')

            result_path = os.path.join(f'save_{args.turn_num}', 'result', method)
            os.makedirs(result_path, exist_ok=True)
            with open(os.path.join(result_path, f'{dataset}.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()

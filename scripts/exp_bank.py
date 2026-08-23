"""Warm up the SCCRS collaborative experience bank E from training splits.

For each training dialogue with recommendation annotations, one Critic (LLM)
call labels every system turn with its meta-action (ask / recommend /
chitchat) and scores the session reward, producing bank entries
{"context", "traj", "reward", "success"} for ExperienceBank
(methods/sccrs.py). Resumable: already banked entries are skipped.

Usage:
  python scripts/exp_bank.py --dataset redial_eval --max_samples 500
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

import core.data as data_mod
from core import config
from core.llm import make_llm

BANK_PROMPT = (
    "You are the Critic of a {domain} conversational recommender system (SCCRS) "
    "archiving a historical dialogue as a collaborative experience.\n"
    "Dialogue:\n{dialog}\n"
    "The user's ground-truth desired {domain}s were: {gt}.\n"
    "1) For EACH assistant turn (in order), label its meta-action with one of: "
    "'ask' (preference/intent question), 'recommend' (proposes items), 'chitchat' (social talk).\n"
    "2) Assign a session reward in [0,1] reflecting whether and how early the desired {domain}s "
    "were recommended and the overall elicitation quality.\n"
    "Respond ONLY with JSON: {{\"actions\": [one label per assistant turn], \"reward\": float}}"
)


def label_dialog(llm, item, domain):
    dialog = data_mod.context_str(item)
    prompt = BANK_PROMPT.format(domain=domain, dialog=dialog,
                                gt=', '.join(item['rec']))
    out = llm.ask_json(None, prompt)
    out = out if isinstance(out, dict) else {}
    actions = out.get('actions') or []
    actions = [str(a).lower() for a in actions
               if str(a).lower() in ('ask', 'recommend', 'chitchat')]
    if not actions:  # parse-failure fallback from outcome only
        actions = ['recommend']
    try:
        reward = float(out.get('reward'))
        reward = min(max(reward, 0.0), 1.0)
    except (TypeError, ValueError):
        # outcome-based fallback: did any assistant turn mention a target?
        text = ' '.join(item['context'][1::2]).lower()
        reward = 1.0 if any(r.lower() in text for r in item['rec']) else 0.2
    return actions, reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='redial_eval',
                        choices=list(config.DATASETS))
    parser.add_argument('--max_samples', type=int, default=500)
    parser.add_argument('--backend', type=str, default=config.DEFAULT_BACKEND,
                        choices=list(config.BACKENDS))
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT)
    parser.add_argument('--out', type=str, default=None)
    parser.add_argument('--seed', type=int, default=config.SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    kg_dataset = config.DATASETS[args.dataset]
    bundle = data_mod.Bundle(args.data_root, kg_dataset)
    llm = make_llm(args.backend, args.model)

    train_data = data_mod.load_train_dialogs(args.data_root, args.dataset)
    train_data = [d for d in train_data if d.get('rec')]
    if args.max_samples and len(train_data) > args.max_samples:
        train_data = random.sample(train_data, args.max_samples)

    out_path = args.out or os.path.join('exp', f'{kg_dataset}_bank.jsonl')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # resumable: skip entries already labelled in a previous (partial) run
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as f:
            for line in f:
                try:
                    done.add(json.loads(line)['context'])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [d for d in train_data if data_mod.context_str(d) not in done]
    if done:
        print(f'resuming: {len(done)} entries already banked, {len(todo)} to go')

    with open(out_path, 'a', encoding='utf-8') as w:
        for item in tqdm(todo, desc=f'bank warm-up ({kg_dataset})'):
            try:
                actions, reward = label_dialog(llm, item, bundle.domain_word)
                w.write(json.dumps({'context': data_mod.context_str(item),
                                    'traj': actions, 'reward': reward,
                                    'success': reward >= 0.6},
                                   ensure_ascii=False) + '\n')
                w.flush()
            except Exception as err:  # noqa: BLE001
                tqdm.write(f'skip sample: {err}')

    print(f'Experience bank saved to {out_path}')


if __name__ == '__main__':
    main()

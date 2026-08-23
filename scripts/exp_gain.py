"""CRAVE verbalized-experience generation on the iEvaLM training splits.

Faithful port of ``CRAVE-main/exp_gain_cot.py`` / ``exp_gain_dca.py``:
  * forward pass : debater0 (and debater1/critic for ``--role dca``) produce
    reasoning + recommendation lists for training dialogues;
  * backward pass: reflection against the ground-truth items, whose final
    "guidelines" section (after the last '####') becomes the experience.

Experiences are retrieved during simulation with BM25 over the dialogue
transcript (see ``methods.crave.ExpStore``).

Usage:
  python scripts/exp_gain.py --dataset redial_eval --role cot --max_samples 200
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
from methods.crave import (CRITIC_PROMPT, DEBATER_0_PROMPT, DEBATER_1_PROMPT,
                           DEBATER_MAX_TOKENS)

# official reflection prompts (exp_gain_cot.py / exp_gain_dca.py), domain-adapted
DEBATER_0_REFLECT_PROMPT = (
    "You are evaluating a {domain} recommender system.\n"
    "Assess the reasoning and recommended {domain}s based on the user query: {user_query}.\n"
    "Here is the reasoning and recommended {domain}s from the system: {debater_0}.\n"
    "Here are the ground truth {domain}s the user wants to watch: {gt_items}.\n"
    "Determine if the reasoning and recommendations are successful by checking the consistency with the ground truth {domain}s and the overlap with recommended {domain}s.\n"
    "First, provide your judgment: success/failure, followed by '####'.\n"
    "Next, analyze why the reasoning/recommendations succeed or fail based on the user query and ground truth {domain}s, followed by '####'.\n"
    "Finally, summarize general guidelines for making {domain} recommendations for similar user queries, based on your analysis."
)

DEBATER_1_REFLECT_PROMPT = (
    "You are evaluating a debate on {domain} recommendations.\n"
    "Assess the reasoning and recommended {domain}s of Debater 1 based on the user query: {user_query} and the initial argument by Debater 0: {debater_0}.\n"
    "Here is the reasoning and recommended {domain}s of Debater 1: {debater_1}.\n"
    "Here are the ground truth {domain}s the user wants to watch: {gt_items}.\n"
    "Determine if Debater 1's reasoning and recommendations are successful by checking the consistency with the ground truth {domain}s and the overlap with recommended {domain}s.\n"
    "First, provide your judgment: success/failure, followed by '####'.\n"
    "Next, analyze why Debater 1's reasoning/recommendations succeed or fail based on the user query and ground truth {domain}s, followed by '####'.\n"
    "Finally, summarize general guidelines for Debater 1 when debating for similar user queries, based on your analysis."
)

CRITIC_REFLECT_PROMPT = (
    "You are evaluating a critique on a debate about {domain} recommendations.\n"
    "Assess the critique provided on the recommendations from two {domain} recommender systems based on the user query: {user_query}.\n"
    "Here is the reasoning and recommendations from Debater 0: {debater_0}\n"
    "Here is the reasoning and recommendations from Debater 1: {debater_1}\n"
    "Here is the critique you need to evaluate: {critic}\n"
    "Here are the ground truth {domain}s the user wants to watch: {gt_items}.\n"
    "Determine if the critique's reasoning and recommendations are successful by checking consistency with the ground truth {domain}s and overlap with highly scored {domain}s.\n"
    "First, provide your judgment: success/failure, followed by '####'.\n"
    "Next, analyze why the critique's reasoning/scoring succeeds or fails based on the user query and ground truth {domain}s, followed by '####'.\n"
    "Finally, summarize general guidelines for critiquing {domain} recommendations for similar user queries, based on your analysis."
)


def transcript(item):
    lines = []
    for i, text in enumerate(item['context']):
        if not text:
            continue
        role = 'user' if i % 2 == 0 else 'assistant'
        lines.append(f'{role}: {text}')
    return '\n'.join(lines)


def guidelines(response):
    """Official experience extraction: text after the last '####'."""
    return response.split('####')[-1].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='redial_eval',
                        choices=list(config.DATASETS))
    parser.add_argument('--role', type=str, default='cot', choices=['cot', 'dca'])
    parser.add_argument('--max_samples', type=int, default=200)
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
    domain = bundle.domain_word
    fmt = lambda p: p.format(domain=domain, domain_cap=domain.capitalize(),
                             user_query='{user_query}', debater_0='{debater_0}',
                             debater_1='{debater_1}', critic='{critic}',
                             gt_items='{gt_items}')
    p_d0, p_d1, p_critic = fmt(DEBATER_0_PROMPT), fmt(DEBATER_1_PROMPT), fmt(CRITIC_PROMPT)
    p_r0, p_r1, p_rc = (fmt(DEBATER_0_REFLECT_PROMPT), fmt(DEBATER_1_REFLECT_PROMPT),
                        fmt(CRITIC_REFLECT_PROMPT))

    llm = make_llm(args.backend, args.model)
    train_data = data_mod.load_train_dialogs(args.data_root, args.dataset)
    train_data = [d for d in train_data if d.get('rec')]
    if args.max_samples and len(train_data) > args.max_samples:
        train_data = random.sample(train_data, args.max_samples)

    out_path = args.out or os.path.join('exp', f'{kg_dataset}_{args.role}_exp.jsonl')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, 'w', encoding='utf-8') as w:
        for item in tqdm(train_data, desc=f'exp gain ({args.role}/{kg_dataset})'):
            query = transcript(item)
            gt_items = '\n'.join(item['rec'])
            try:
                # forward pass
                d0 = llm.ask(None, p_d0.format(user_query=query),
                             max_tokens=DEBATER_MAX_TOKENS)
                if args.role == 'dca':
                    d1 = llm.ask(None, p_d1.format(user_query=query, debater_0=d0),
                                 max_tokens=DEBATER_MAX_TOKENS)
                    critic = llm.ask(None, p_critic.format(
                        user_query=query, debater_0=d0, debater_1=d1),
                        max_tokens=DEBATER_MAX_TOKENS)
                # backward pass -> verbalized experience
                exps = []
                r0 = llm.ask(None, p_r0.format(user_query=query, debater_0=d0,
                                               gt_items=gt_items),
                             max_tokens=DEBATER_MAX_TOKENS)
                exps.append(guidelines(r0))
                if args.role == 'dca':
                    r1 = llm.ask(None, p_r1.format(user_query=query, debater_0=d0,
                                                   debater_1=d1, gt_items=gt_items),
                                 max_tokens=DEBATER_MAX_TOKENS)
                    rc = llm.ask(None, p_rc.format(user_query=query, debater_0=d0,
                                                   debater_1=d1, critic=critic,
                                                   gt_items=gt_items),
                                 max_tokens=DEBATER_MAX_TOKENS)
                    exps += [guidelines(r1), guidelines(rc)]

                w.write(json.dumps({'context': query, 'gt': item['rec'],
                                    'exp': '\n'.join(exps)}, ensure_ascii=False) + '\n')
                w.flush()
            except Exception as err:  # noqa: BLE001
                tqdm.write(f'skip sample: {err}')

    print(f'Experiences saved to {out_path}')


if __name__ == '__main__':
    main()

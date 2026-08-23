"""Main driver: iEvaLM LLM-user-simulation multi-turn evaluation.

Usage:
  python scripts/simulate.py --dataset redial_eval --method macrs
  python scripts/simulate.py --dataset opendialkg_eval --method crave_dca --backend deepseek
"""
import argparse
import copy
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

import core.data as data_mod
from core import config
from core import ollama_watchdog as watchdog_mod
from core.llm import make_llm
from core.simulator import SeekerSimulator
from methods import METHOD_NAMES, build_method

RECOMMENDATION_TEMPLATE = 'I would recommend the following items: {}:'


def get_exist_dialog_set(save_dir):
    return {os.path.splitext(f)[0] for f in os.listdir(save_dir)}


def _refresh_llms(args, crs_llm, sim_llm):
    """Recreate both LLM clients (dead connections after a watchdog restart)."""
    crs_llm = make_llm(args.backend, args.model, think=args.think)
    if args.sim_backend is None and args.sim_model is None:
        sim_llm = crs_llm
    else:
        sim_llm = make_llm(args.sim_backend or args.backend, args.sim_model,
                           think=args.think)
    return crs_llm, sim_llm


def _simulate_one(args, bundle, dialog_id2data, dialog_id, method, sim_llm, save_dir):
    """Simulate one dialogue; isolated so run() can survive single-dialog failures."""
    data = dialog_id2data[dialog_id]
    conv_dict = copy.deepcopy(data)
    context = conv_dict['context']

    simulator = SeekerSimulator(sim_llm, conv_dict['rec'],
                                use_role_guard=args.seeker_role_guard)
    simulator.add_context(context)

    context_dict = []
    for i, text in enumerate(context):
        if len(text) == 0:
            continue
        context_dict.append({'role': 'user' if i % 2 == 0 else 'assistant',
                             'content': text})

    # one turn = ONE assistant (system) reply; seed-context assistant replies
    # already consume part of the turn budget
    seed_turns = sum(1 for e in context_dict if e['role'] == 'assistant')
    n_sim_turns = max(args.turn_num - seed_turns, 0)

    rec_success = False
    success_turn = None
    silent_streak = 0
    aborted_silence = False
    method.reset()
    method.seed_turns(seed_turns)

    for i in range(n_sim_turns):
        # ---- recommender: ranking (official: get_rec first) ----
        rec_items, rec_labels = method.get_rec(conv_dict)
        # unified presentation window: success detection, the fallback listing
        # and the saved rec_items share the same capped top-K
        presented = rec_items[0][:config.REC_LIST_TOPK]
        for rec_label in rec_labels:
            if rec_label in presented:
                rec_success = True
                break
        if rec_success and success_turn is None:
            success_turn = seed_turns + i + 1

        # ---- recommender: utterance (official: get_conv) ----
        recommender_text = method.get_conv(conv_dict)

        # ---- fallback: top-k ranked list on success or timeout ----
        if rec_success or i == n_sim_turns - 1:
            rec_items_str = ''
            for j, rec_item in enumerate(presented):
                rec_items_str += f"{j + 1}: {bundle.id2entity[rec_item]}\n"
            recommender_text = RECOMMENDATION_TEMPLATE.format(rec_items_str) \
                + recommender_text

        recommender_resp_entity = bundle.get_entity(recommender_text) \
            if args.extract_entities else []
        conv_dict['context'].append(recommender_text)
        if args.extract_entities:
            conv_dict['entity'] = list(set(conv_dict['entity'] + recommender_resp_entity))

        context_dict.append({
            'role': 'assistant',
            'content': recommender_text,
            'entity': recommender_resp_entity,
            'rec_items': presented,
            'rec_success': rec_success,
            'turn': seed_turns + i + 1,
        })

        # ---- seeker ----
        simulator.observe(recommender_text)
        # the raw completion is written back; the leakage-filtered prefixed
        # reply only re-enters the seeker's own prompt
        seeker_text, _seeker_prompt_reply = simulator.respond(rec_success)

        seeker_resp_entity = bundle.get_entity(seeker_text) \
            if args.extract_entities else []
        context_dict.append({
            'role': 'user',
            'content': seeker_text,
            'entity': seeker_resp_entity,
        })
        conv_dict['context'].append(seeker_text)
        if args.extract_entities:
            conv_dict['entity'] = list(set(conv_dict['entity'] + seeker_resp_entity))

        if rec_success:
            break

        # ---- silence circuit breaker ----
        silent_streak = silent_streak + 1 \
            if seeker_text == config.SEEKER_SILENCE_FALLBACK else 0
        if not rec_success and silent_streak >= config.SEEKER_MAX_SILENT_TURNS:
            aborted_silence = True
            line = (f'{dialog_id}: seeker silent for {silent_streak} consecutive '
                    f'turns, aborted at turn {seed_turns + i + 1} without success')
            tqdm.write(f'[silence] {line}')
            with open(os.path.join(save_dir, 'silences.log'), 'a',
                      encoding='utf-8') as f:
                f.write(line + '\n')
            break

    # ---- post-session hook (SCCRS: online experience-bank update) ----
    if hasattr(method, 'finish_session'):
        method.finish_session(rec_success, success_turn, args.turn_num)

    # seed fields (entity/rec/resp/template) stay at the top level of the
    # original sample; simulator_dialog keeps only runtime-generated info
    sim_dialog = {'context': context_dict,
                  'rec_success': rec_success,
                  'success_turn': success_turn}
    if aborted_silence:
        sim_dialog['aborted'] = 'seeker_silence'
    if args.extract_entities:
        sim_dialog['entity'] = conv_dict['entity']
    data['simulator_dialog'] = sim_dialog
    data['rec_success'] = rec_success
    with open(os.path.join(save_dir, f'{dialog_id}.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run(args):
    random.seed(args.seed)
    kg_dataset = config.DATASETS[args.dataset]

    bundle = data_mod.Bundle(args.data_root, kg_dataset)
    dialog_id2data = data_mod.load_dialogs(args.data_root, args.dataset)

    crs_llm = make_llm(args.backend, args.model, think=args.think)
    if args.sim_backend is None and args.sim_model is None:
        sim_llm = crs_llm
    else:
        sim_llm = make_llm(args.sim_backend or args.backend, args.sim_model,
                           think=args.think)

    method = build_method(args.method, bundle, crs_llm,
                          exp_k=args.exp_k, exp_file=args.exp_file,
                          bank_file=args.bank_file, bank_k=args.bank_k,
                          sccrs_no_sa=args.sccrs_no_sa, sccrs_no_er=args.sccrs_no_er,
                          sccrs_session_cap=args.sccrs_session_cap,
                          max_turns=args.turn_num)

    save_dir = args.save_dir or os.path.join(
        f'save_{args.turn_num}', 'chat', method.name, args.dataset)
    os.makedirs(save_dir, exist_ok=True)

    dialog_id_set = set(dialog_id2data.keys()) - get_exist_dialog_set(save_dir)
    if args.limit and len(dialog_id_set) > args.limit:
        dialog_id_set = set(random.sample(sorted(dialog_id_set), args.limit))

    pbar = tqdm(total=len(dialog_id_set), desc=f'{method.name}/{args.dataset}')
    # Ollama watchdog: restart a crashed/wedged local server instead of
    # letting one bad LLM call abort the whole run
    watchdog = None
    if 'ollama' in crs_llm.base_url:
        watchdog = watchdog_mod.Watchdog(crs_llm.base_url)
    errors_log = os.path.join(save_dir, 'errors.log')
    consecutive_failures = 0
    dialogs_done = 0

    while dialog_id_set:
        dialog_id = random.choice(tuple(dialog_id_set))
        try:
            _simulate_one(args, bundle, dialog_id2data, dialog_id,
                          method, sim_llm, save_dir)
        except Exception as exc:  # noqa: BLE001 - one dialog must not kill the run
            consecutive_failures += 1
            err_line = f'{dialog_id}: {type(exc).__name__}: {exc}'
            tqdm.write(f'\n[ERROR] {err_line}')
            with open(errors_log, 'a', encoding='utf-8') as f:
                f.write(err_line + '\n')
            if watchdog is not None:
                if not watchdog.healthy():
                    tqdm.write('[watchdog] Ollama not responding, restarting...')
                    if watchdog.restart(crs_llm.model):
                        crs_llm, sim_llm = _refresh_llms(args, crs_llm, sim_llm)
                        method.set_llm(crs_llm)
                        consecutive_failures = 0
                        tqdm.write('[watchdog] Ollama restarted OK')
                    elif consecutive_failures >= config.OLLAMA_MAX_CONSECUTIVE_FAILURES:
                        raise RuntimeError(
                            f'{consecutive_failures} consecutive dialogs failed and '
                            f'Ollama would not restart; see {errors_log}') from exc
                elif consecutive_failures >= config.OLLAMA_MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(
                        f'{consecutive_failures} consecutive dialogs failed; '
                        f'see {errors_log}') from exc
            elif consecutive_failures >= config.OLLAMA_MAX_CONSECUTIVE_FAILURES:
                raise
        else:
            consecutive_failures = 0
            dialogs_done += 1
            if (watchdog is not None
                    and dialogs_done % config.OLLAMA_RESTART_EVERY == 0):
                # periodic recycling: flush Ollama's growing KV-cache memory
                tqdm.write(f'[watchdog] recycling Ollama after {dialogs_done} dialogs')
                if watchdog.restart(crs_llm.model):
                    crs_llm, sim_llm = _refresh_llms(args, crs_llm, sim_llm)
                    method.set_llm(crs_llm)
                    tqdm.write('[watchdog] Ollama restarted OK')
                else:
                    tqdm.write('[watchdog] periodic restart FAILED (continuing)')

        pbar.update(1)
        dialog_id_set -= get_exist_dialog_set(save_dir)
        dialog_id_set.discard(dialog_id)   # failed dialogs are skipped, not retried
    pbar.close()
    print(f'Saved dialogues under: {save_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='iEvaLM-style multi-turn simulation')
    parser.add_argument('--dataset', type=str, default='redial_eval',
                        choices=list(config.DATASETS))
    parser.add_argument('--method', type=str, default='macrs', choices=METHOD_NAMES)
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
                        help='enable reasoning-model thinking (default off); hidden '
                             'reasoning tokens share the max_tokens budget')
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--limit', type=int, default=None,
                        help='simulate only N dialogues (for debugging)')
    parser.add_argument('--seed', type=int, default=config.SEED)
    parser.add_argument('--exp_k', type=int, default=0)
    parser.add_argument('--exp_file', type=str, default=None,
                        help='experience JSONL produced by exp_gain.py')
    parser.add_argument('--bank_file', type=str, default=None,
                        help='experience bank JSONL produced by exp_bank.py')
    parser.add_argument('--bank_k', type=int, default=3,
                        help='top-K collaborative experiences retrieved per turn')
    parser.add_argument('--sccrs_no_sa', action='store_true',
                        help='ablation: disable Socratic Asking (direct attribute asking)')
    parser.add_argument('--sccrs_no_er', action='store_true',
                        help='ablation: disable Collaborative Experience Retrieval')
    parser.add_argument('--sccrs_session_cap', type=int, default=500,
                        help='max online experience-bank expansions per run')
    parser.add_argument('--extract_entities', action='store_true')
    args = parser.parse_args()
    run(args)

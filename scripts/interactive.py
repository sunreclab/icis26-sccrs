"""Interactive chat CLI: live console conversation with any reproduced method
on any dataset (human as the user). Target mode follows the official iEvaLM
mechanics (per-turn ranking, success detection, fallback list, final report);
demo mode is free-form chat without a goal item. Sessions are saved under
``save_interactive/``.

Usage:
  python scripts/interactive.py                       # fully interactive setup
  python scripts/interactive.py --dataset redial_eval --method sccrs --backend deepseek
  python scripts/interactive.py --target random       # random catalog item as goal
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rapidfuzz import fuzz

import core.data as data_mod
from core import config
from core.llm import make_llm
from methods import METHOD_NAMES, build_method

RECOMMENDATION_TEMPLATE = 'I would recommend the following items: {}:'
MAX_TURNS = config.MAX_TURNS

DEMO_ACCEPT_PROMPT = (
    "The user is chatting with a {domain} recommender. The recommender just "
    "suggested these items: {items}.\n"
    'The user now says: "{user_text}"\n'
    "Does the user explicitly accept or agree to watch/read any of the "
    "recommended items?\n"
    'Respond ONLY with JSON: {{"accepted": bool}}'
)


def _check_demo_acceptance(llm, user_text, presented_ids, bundle):
    """LLM-judged acceptance of the presented items (demo-mode success signal)."""
    items = ', '.join(bundle.id2entity[i] for i in presented_ids)
    prompt = DEMO_ACCEPT_PROMPT.format(domain=bundle.domain_word,
                                       items=items, user_text=user_text)
    out = llm.ask_json(None, prompt)
    return bool(out.get('accepted')) if isinstance(out, dict) else False


def choose(prompt, options, default=None):
    """Menu selection from stdin: a number, a name, or Enter for the default."""
    print(f'\n{prompt}')
    for i, opt in enumerate(options, 1):
        mark = ' (default)' if opt == default else ''
        print(f'  {i}. {opt}{mark}')
    hint = f'enter number 1-{len(options)} or the name'
    hint += f'; Enter = {default}' if default else ''
    print(f'({hint})')
    while True:
        raw = input('> ').strip()
        if not raw and default is not None:
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        print(f'invalid choice: type a number 1-{len(options)} or one of '
              f'{", ".join(options)}')


def choose_model(default_model):
    """Single-step LLM selection: keep the default or type another model."""
    available = None
    try:
        import json as _json
        import urllib.request
        tags_url = config.BACKENDS['ollama']['base_url'].replace(
            '/v1', '/api/tags')
        with urllib.request.urlopen(tags_url, timeout=5) as resp:
            available = [m['name'] for m in _json.load(resp)['models']]
    except Exception:
        available = None              # ollama unreachable: skip validation
    print(f'\nLLM model [{default_model}]  (local ollama)')
    print('(Enter = keep default, or type another installed model name;'
          ' use --backend deepseek for the API backend)')
    while True:
        raw = input('> ').strip()
        model = raw or default_model
        if available is None or model in available:
            return model
        print(f"  model '{model}' is not installed in ollama; available: "
              f"{', '.join(available)}")


def show_trace(method):
    """Test-mode display: print the internal operations recorded by the method
    since the last call, clear the buffer, and return the events."""
    if not method.trace:
        return []
    print('  --- internal operations '.ljust(66, '-'))
    for ev in method.trace:
        print(f'  [{ev["stage"]}] {ev["detail"]}')
        for k, v in ev['data'].items():
            text = str(v)
            if len(text) > 180:
                text = text[:180] + '...'
            print(f'      {k}: {text}')
    print('  ' + '-' * 64)
    events = method.trace
    method.trace = []
    return events


def search_entity(bundle, query):
    """Fuzzy-match free text to a catalog entity name."""
    best, best_score = None, 0
    for iid, info in bundle.id2info.items():
        score = fuzz.WRatio(query.lower(), info['name'].lower())
        if score > best_score:
            best, best_score = iid, score
    if best is None or best_score < 60:
        return None
    return bundle.id2entityid.get(best)


def pick_target(bundle, mode, seed=None):
    """Resolve the goal item: 'random', a search string, or None (demo)."""
    if mode is None:
        return None
    if mode == 'random':
        rng = random.Random(seed if seed is not None else time.time_ns())
        item_id = rng.choice([iid for iid in bundle.id2info
                              if iid in bundle.id2entityid])
        return bundle.id2entityid[item_id]
    return search_entity(bundle, mode)


def run_session(method, bundle, target_eid, llm, max_turns=MAX_TURNS):
    """Session loop with the official iEvaLM turn mechanics (human as seeker)."""
    context = []            # conv_dict view: user = even, assistant = odd
    transcript = []         # saving view with roles and per-turn metadata
    method.reset()

    target_name = bundle.id2entity[target_eid] if target_eid else None
    rec_success, success_turn, last_ranks = False, None, []
    prev_presented = []     # last turn's rec items (for demo acceptance check)

    print('\n' + '=' * 66)
    if target_name:
        print(f'Goal item (keep it in mind, do not say it aloud): {target_name}')
        print(f'Try to make the system recommend it within {max_turns} turns.')
    else:
        print('Demo mode: free-form chat, no goal item.')
    print('Commands: /help /ranking /state /exit')
    print('=' * 66)

    turn = 0
    while turn < max_turns:
        try:
            user_text = input('\nYou: ').strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not user_text:
            continue
        if user_text in ('/exit', '/quit'):
            break
        if user_text == '/help':
            print('  /exit     end the session\n  /ranking  show the latest ranking'
                  '\n  /state    turn & goal status')
            continue
        if user_text == '/ranking':
            names = [bundle.id2entity[i] for i in last_ranks[:20]]
            print('\n'.join(f'  {n}. {t}' for n, t in enumerate(names, 1)) or '(no ranking yet)')
            continue
        if user_text == '/state':
            print(f'turn {turn}/{max_turns}; goal '
                  f'{"reached" if rec_success else "not reached yet"}')
            continue

        # ---- demo mode: LLM-judged acceptance of prev turn's recs ----
        if not target_eid and prev_presented and not rec_success:
            if _check_demo_acceptance(llm, user_text, prev_presented, bundle):
                context.append(user_text)
                transcript.append({'role': 'user', 'content': user_text,
                                   'turn': turn + 1})
                rec_success, success_turn = True, turn + 1
                print('\n>>> Recommendation accepted. Session complete.')
                break

        context.append(user_text)
        transcript.append({'role': 'user', 'content': user_text, 'turn': turn + 1})

        # ---- recommender turn (official order: get_rec -> get_conv) ----
        print('(thinking...)')
        conv_dict = {'context': context, 'rec': [], 'entity': []}
        rec_items, _ = method.get_rec(conv_dict)
        last_ranks = rec_items[0]
        # unified presentation window (same protocol as simulate.py)
        presented = last_ranks[:config.REC_LIST_TOPK]
        if target_eid and target_eid in presented:
            rec_success, success_turn = True, success_turn or turn + 1
        response = method.get_conv(conv_dict)
        turn_trace = show_trace(method) if method.verbose else []

        # ---- official fallback: top-k list on success or at the last turn ----
        if rec_success or turn == max_turns - 1:
            listing = ''.join(f'{j + 1}: {bundle.id2entity[i]}\n'
                              for j, i in enumerate(presented))
            response = RECOMMENDATION_TEMPLATE.format(listing) + response

        print(f'\nAssistant: {response}')
        context.append(response)
        transcript.append({'role': 'assistant', 'content': response,
                           'turn': turn + 1, 'rec_items': presented,
                           'rec_success': rec_success,
                           'trace': turn_trace})
        prev_presented = presented
        turn += 1

        if rec_success:
            print('\n>>> The goal item was recommended. Session complete.')
            break

    report = summarize(bundle, target_eid, last_ranks, rec_success, success_turn,
                       turn, max_turns)
    return transcript, target_name, report


def summarize(bundle, target_eid, ranks, rec_success, success_turn, turns_used,
              max_turns):
    report = {'turns_used': turns_used, 'max_turns': max_turns,
              'rec_success': rec_success, 'success_turn': success_turn}
    if target_eid:
        report['target'] = bundle.id2entity.get(target_eid)
        if target_eid in ranks:
            report['target_rank'] = ranks.index(target_eid) + 1
            for k in (1, 3, 5):
                report[f'hit@{k}'] = int(report['target_rank'] <= k)
                report[f'recall@{k}'] = 1.0 if report['target_rank'] <= k else 0.0
        else:
            report['target_rank'] = None
    return report


def main():
    parser = argparse.ArgumentParser(description='Interactive CRS chat CLI')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(config.DATASETS))
    parser.add_argument('--method', type=str, default=None, choices=METHOD_NAMES)
    parser.add_argument('--backend', type=str, default=None,
                        choices=list(config.BACKENDS),
                        help='LLM backend; interactive mode defaults to local '
                             'ollama and no longer asks this question')
    parser.add_argument('--model', type=str, default=None,
                        help='override the backend default model')
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT)
    parser.add_argument('--target', type=str, default=None,
                        help="'random', a title search string, or 'none' for demo mode")
    # method-specific options (same meaning as in simulate.py)
    parser.add_argument('--bank_file', type=str, default=None)
    parser.add_argument('--bank_k', type=int, default=3)
    parser.add_argument('--exp_k', type=int, default=0)
    parser.add_argument('--exp_file', type=str, default=None)
    parser.add_argument('--sccrs_no_sa', action='store_true')
    parser.add_argument('--sccrs_no_er', action='store_true')
    parser.add_argument('--turn_num', type=int, default=MAX_TURNS)
    parser.add_argument('--save_dir', type=str, default='save_interactive')
    parser.add_argument('--verbose', action='store_true',
                        help='test mode: show every internal agent operation '
                             '(routing, decisions, belief states, rankings)')
    args = parser.parse_args()

    # ---- interactive configuration (dataset / method / model) ----
    dataset = args.dataset or choose('Select dataset:', list(config.DATASETS),
                                     default='redial_eval')
    method_name = args.method or choose('Select method:', METHOD_NAMES,
                                        default='sccrs')
    backend = args.backend or config.DEFAULT_BACKEND
    default_model = config.BACKENDS[backend]['model']
    if args.model:
        model = args.model
    elif backend != config.DEFAULT_BACKEND:
        model = default_model       # non-default backend: use its own default
    else:
        model = choose_model(default_model)

    # ---- display mode: pure chat vs test mode (internal operations) ----
    if args.verbose:
        verbose = True
    else:
        mode = choose('Display mode:',
                      ['pure chat (conversation only)',
                       'test mode (show internal agent operations: which agent '
                       'produced what, routing & decisions)'],
                      default='pure chat (conversation only)')
        verbose = mode.startswith('test')

    if args.target is not None:
        target_mode = None if args.target.lower() == 'none' else args.target
    else:
        target_mode = choose('Goal item for this session?',
                             ['random', 'search by title', 'none (demo mode)'],
                             default='random')
        if target_mode == 'none (demo mode)':
            target_mode = None
        elif target_mode == 'search by title':
            target_mode = input('Type a title (or part of it): ').strip() or 'random'

    kg_dataset = config.DATASETS[dataset]
    bundle = data_mod.Bundle(args.data_root, kg_dataset)
    llm = make_llm(backend, model)
    # per-dataset experience bank auto-resolution (same convention as
    # sample_run.py / exp_bank.py)
    bank_file = args.bank_file
    if bank_file is None:
        candidate = os.path.join('exp', f'{kg_dataset}_bank.jsonl')
        if os.path.exists(candidate):
            bank_file = candidate
    method = build_method(method_name, bundle, llm,
                          exp_k=args.exp_k, exp_file=args.exp_file,
                          bank_file=bank_file, bank_k=args.bank_k,
                          sccrs_no_sa=args.sccrs_no_sa, sccrs_no_er=args.sccrs_no_er,
                          max_turns=args.turn_num)
    method.verbose = verbose

    target_eid = pick_target(bundle, target_mode)
    if target_mode and target_mode != 'random' and target_eid is None:
        print('no matching catalog item found, falling back to random')
        target_eid = pick_target(bundle, 'random')

    print(f'\nStarting: dataset={dataset} method={method_name} '
          f'backend={backend} model={model} '
          f'display={"test" if verbose else "pure-chat"} '
          f'bank={bank_file or "none"}')

    transcript, target_name, report = run_session(
        method, bundle, target_eid, llm, max_turns=args.turn_num)

    # ---- final report + saving ----
    print('\n--- Session report ---')
    for k, v in report.items():
        print(f'{k:>13}: {v}')

    os.makedirs(args.save_dir, exist_ok=True)
    session_id = time.strftime('%Y%m%d-%H%M%S')
    out_path = os.path.join(args.save_dir,
                            f'{session_id}_{method_name}_{dataset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'session_id': session_id, 'dataset': dataset,
                   'method': method_name, 'backend': backend, 'model': model,
                   'display': 'test' if verbose else 'pure_chat',
                   'target': target_name, 'context': transcript,
                   'report': report}, f, ensure_ascii=False, indent=2)
    print(f'\nSession saved to {out_path}')
    if hasattr(method, 'finish_session'):
        method.finish_session(report['rec_success'], report['success_turn'],
                              args.turn_num)


if __name__ == '__main__':
    main()

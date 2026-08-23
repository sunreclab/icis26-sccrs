"""Socraticness evaluation over saved dialogues: LLM-judge rubric scoring,
belief-clarity mechanism analysis and efficiency (AT) decomposition.

Companion to the SCCRS Socratic component. Works on any dialogue folder
produced by simulate.py (``{save_root}/chat/{method}/{dataset}``), so SCCRS,
its ablations (--sccrs_no_sa) and baselines can be compared directly.

For every dialogue, ONE judge call scores each system utterance:
  * question detection;
  * the five Socraticness rubric criteria the Socratic Asking Agent
    instantiates (grounding / clarity_targeting / maieutic / openness /
    non_premature);
  * intent clarity before/after the system turn (per-turn Delta-clarity).

Outputs a per-dataset comparison table ('*' = best), an efficiency
decomposition, and JSON details under ``{save_root}/socratic/``.

Usage:
  python scripts/socratic_eval.py --turn_num 15
  python scripts/socratic_eval.py --save_root save_15 --dataset redial_eval `
      --methods sccrs sccrs_no_sa macrs --backend deepseek
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import config
from core.llm import make_llm
from methods import METHOD_NAMES
from scripts.evaluate import success_turn_of, turns_of

RUBRIC_DIMS = ['grounding', 'clarity_targeting', 'maieutic', 'openness',
               'non_premature']

JUDGE_PROMPT = (
    "You are an expert evaluator of Socratic questioning in {domain} "
    "conversational recommendation.\n"
    "A system question is Socratic only if it satisfies the five-criterion "
    "rubric: (1) grounding - anchored in what the user said most recently; "
    "(2) clarity_targeting - probes the vaguest aspect of the user's intent; "
    "(3) maieutic - elicits the reasons, assumptions or trade-offs behind the "
    "user's STATED preferences instead of requesting a new attribute "
    "(slot-filling); (4) openness - open-ended and non-leading; "
    "(5) non_premature - does not imply or mention a specific item.\n\n"
    "Dialogue (roles alternate user / system):\n{dialogue}\n\n"
    "Evaluate EVERY system turn (indices given). Respond ONLY with JSON:\n"
    "{{\"turns\": [{{\"index\": int, \"is_question\": bool, "
    "\"scores\": {{\"grounding\": 0-1, \"clarity_targeting\": 0-1, "
    "\"maieutic\": 0-1, \"openness\": 0-1, \"non_premature\": 0-1}} "
    "(scores only if is_question, else omit), "
    "\"clarity_before\": 0-1, \"clarity_after\": 0-1}}]}}\n"
    "clarity_before/clarity_after: how clear the user's {domain} intent is "
    "immediately before / after this system turn, judged from the dialogue."
)

TABLE_ROWS = ['socraticness', 'grounding', 'clarity_targeting', 'maieutic',
              'openness', 'non_premature',
              'questions_per_session', 'clarity_gain_per_question',
              'clarity_gain_other_turns', 'success_rate', 'avg_turns',
              'avg_turns_all']


def strip_fallback(text):
    """Drop the official fallback listing prepended on success/timeout."""
    marker = 'I would recommend the following items: '
    if marker in text:
        text = text[text.index(marker):]
        return text[text.index(':') + 1:].strip() if ':' in text else text
    return text


def dialog_view(path):
    """Alternating user/system transcript from a saved simulation file."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    turns = []
    for entry in data['simulator_dialog']['context']:
        if not isinstance(entry, dict):
            continue
        role = 'system' if entry['role'] == 'assistant' else 'user'
        turns.append({'role': role, 'content': strip_fallback(entry['content'])})
    return turns, data


def judge_dialog(llm, domain, turns):
    """One judge call per dialogue; returns per-system-turn records."""
    system_idx = [i for i, t in enumerate(turns) if t['role'] == 'system']
    if not system_idx:
        return []
    lines = '\n'.join(f'[{i}] {t["role"]}: {t["content"]}'
                      for i, t in enumerate(turns))
    prompt = JUDGE_PROMPT.format(domain=domain, dialogue=lines)
    judged = llm.ask_json(None, prompt)
    judged = judged.get('turns', []) if isinstance(judged, dict) else \
        (judged if isinstance(judged, list) else [])
    by_index = {t.get('index'): t for t in judged if isinstance(t, dict)}
    out = []
    for i in system_idx:
        rec = by_index.get(i) or {}
        scores = rec.get('scores') if rec.get('is_question') else None
        out.append({
            'index': i,
            'is_question': bool(rec.get('is_question')),
            'scores': {d: _num((scores or {}).get(d), None) for d in RUBRIC_DIMS}
            if scores else None,
            'clarity_before': _num(rec.get('clarity_before'), None),
            'clarity_after': _num(rec.get('clarity_after'), None),
        })
    return out


def _num(v, default):
    try:
        v = float(v)
        return v if not math.isnan(v) else default
    except (TypeError, ValueError):
        return default


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def aggregate(dialog_stats):
    """Pool per-dialogue judge records into one method-level report."""
    all_scores, deltas = defaultdict(list), defaultdict(list)
    n_questions, n_turns, n_success, turns_used = [], [], 0, []
    for stats in dialog_stats:
        n_questions.append(sum(r['is_question'] for r in stats['judged']))
        n_turns.append(len(stats['judged']))
        n_success += int(stats['rec_success'])
        turns_used.append(stats['actual_turns'])
        for rec in stats['judged']:
            delta = None
            if rec['clarity_before'] is not None and rec['clarity_after'] is not None:
                delta = rec['clarity_after'] - rec['clarity_before']
            key = 'question' if rec['is_question'] else 'other'
            if delta is not None:
                deltas[key].append(delta)
            if rec['scores']:
                for d in RUBRIC_DIMS:
                    if rec['scores'][d] is not None:
                        all_scores[d].append(rec['scores'][d])

    socraticness = _mean([v for vals in all_scores.values() for v in vals])
    n_dialogs = max(len(dialog_stats), 1)
    return {
        'n_dialogs': len(dialog_stats),
        'socraticness': socraticness,
        **{d: _mean(all_scores[d]) for d in RUBRIC_DIMS},
        'questions_per_session': sum(n_questions) / n_dialogs,
        'clarity_gain_per_question': _mean(deltas['question']),
        'clarity_gain_other_turns': _mean(deltas['other']),
        'success_rate': n_success / n_dialogs,
        'avg_turns': _mean([t for t, s in zip(turns_used, dialog_stats)
                            if s['rec_success']]),
        'avg_turns_all': sum(turns_used) / n_dialogs,
    }


def print_comparison(dataset, reports, out_path=None):
    methods = list(reports.keys())
    print(f'\n{"=" * 74}\nSocraticness & efficiency -- {dataset}\n{"=" * 74}')
    widths = {m: max(len(m), 9) for m in methods}
    header = f'{"metric":>26} | ' + ' | '.join(m.rjust(widths[m]) for m in methods)
    print(header)
    print('-' * len(header))

    lines = [header, '-' * len(header)]
    for metric in TABLE_ROWS:
        values = {m: reports[m].get(metric) for m in methods}
        numeric = {m: v for m, v in values.items()
                   if isinstance(v, (int, float)) and not math.isnan(v)}
        best = None
        if numeric and metric not in ('clarity_gain_other_turns',):
            if metric in ('questions_per_session', 'avg_turns', 'avg_turns_all'):
                best = min(numeric, key=numeric.get)   # efficiency: lower better
            else:
                best = max(numeric, key=numeric.get)
        cells = []
        for m in methods:
            v = values[m]
            text = f'{v:.4f}' if isinstance(v, (int, float)) else '-'
            if m == best:
                text += '*'
            cells.append(text.rjust(widths[m]))
        row = f'{metric:>26} | ' + ' | '.join(cells)
        print(row)
        lines.append(row)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')


def evaluate_methods(method_dirs, domain, llm, limit, out_dir, tag):
    """Judge + aggregate + compare a set of {method: dialogue_dir} pairs."""
    reports, details = {}, {}
    for method, save_path in method_dirs.items():
        if not os.path.isdir(save_path):
            continue
        files = sorted(os.listdir(save_path))
        if limit:
            files = files[:limit]
        if not files:
            continue
        print(f'\n[judge] {method}: {len(files)} dialogues')

        dialog_stats = []
        for fname in files:
            turns, data = dialog_view(os.path.join(save_path, fname))
            judged = judge_dialog(llm, domain, turns)
            dialog_stats.append({
                'dialog_id': os.path.splitext(fname)[0],
                'rec_success': bool(data.get('rec_success')),
                'success_turn': success_turn_of(data['simulator_dialog']),
                'actual_turns': turns_of(data['simulator_dialog']),
                'judged': judged,
            })
        reports[method] = aggregate(dialog_stats)
        details[method] = dialog_stats

    if reports:
        print_comparison(tag, reports,
                         os.path.join(out_dir, f'comparison_{tag}.txt'))
        with open(os.path.join(out_dir, f'{tag}.json'), 'w',
                  encoding='utf-8') as f:
            json.dump({'reports': reports, 'details': details}, f,
                      ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description='Socraticness rubric scoring + clarity-gain analysis')
    parser.add_argument('--save_root', type=str, default=None,
                        help='root containing chat/{method}/{dataset} (default save_{turn_num})')
    parser.add_argument('--turn_num', type=int, default=config.MAX_TURNS)
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(config.DATASETS))
    parser.add_argument('--methods', nargs='+', default=None,
                        help=f'subset of (or variant of) {METHOD_NAMES}')
    parser.add_argument('--limit', type=int, default=None,
                        help='judge at most N dialogues per method (cost control)')
    parser.add_argument('--backend', type=str, default=config.DEFAULT_BACKEND,
                        choices=list(config.BACKENDS))
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--data_root', type=str, default=config.DATA_ROOT)
    args = parser.parse_args()

    save_root = args.save_root or f'save_{args.turn_num}'
    llm = make_llm(args.backend, args.model)
    out_dir = os.path.join(save_root, 'socratic')

    # standard layout: {save_root}/chat/{method}/{dataset}
    chat_root = os.path.join(save_root, 'chat')
    if os.path.isdir(chat_root):
        datasets = [args.dataset] if args.dataset else list(config.DATASETS)
        for dataset in datasets:
            domain = config.DATASETS[dataset]
            methods = args.methods or sorted(
                m for m in os.listdir(chat_root)
                if os.path.isdir(os.path.join(chat_root, m, dataset)))
            method_dirs = {m: os.path.join(chat_root, m, dataset) for m in methods}
            evaluate_methods(method_dirs, domain, llm,
                             args.limit, out_dir, tag=dataset)
        return

    # flat layout: {save_root}/{method} (e.g. smoke-test folders)
    domain = config.DATASETS[args.dataset] if args.dataset else 'flat'
    methods = args.methods or sorted(
        m for m in os.listdir(save_root) if os.path.isdir(os.path.join(save_root, m)))
    method_dirs = {m: os.path.join(save_root, m) for m in methods}
    tag = args.dataset or 'flat'
    evaluate_methods(method_dirs, domain, llm,
                     args.limit, out_dir, tag=tag)


if __name__ == '__main__':
    main()

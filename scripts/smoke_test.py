"""Offline pipeline smoke test (no real LLM required): runs a few simulated
dialogues per method with a deterministic FakeLLM and checks data loading,
the simulation loop, fallback logic, saving and metrics end-to-end.
"""
import os
import shutil
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.evaluate as evaluate
import scripts.simulate as simulate
from core import config
from core.llm import LLM


class FakeLLM(LLM):
    """Deterministic stand-in that dispatches on prompt signatures."""

    def __init__(self):
        self.backend, self.model = 'fake', 'fake-model'
        self.base_url = 'fake://localhost'   # not 'ollama': skip the watchdog
        self.temperature, self.max_tokens, self.max_retries = 0.0, 128, 1

    def chat(self, messages, temperature=None, max_tokens=None, stop=None,
             response_json=False):
        text = messages[-1]['content']
        if 'You are a seeker' in text:
            return 'Not really. I like comedy movies with funny characters.'
        if 'scoring a finished' in text:                     # SCCRS session reward
            return '{"reward": 0.9}'
        if 'You are the Critic' in text:                     # SCCRS critic
            return ('{"intent_clarity": 0.4, "preference_confidence": 0.6, '
                    '"interaction_satisfaction": 0.7, "turn_reward": 0.1, '
                    '"ask_gain": 0.3, '
                    '"intent_query": "Police Academy comedy", '
                    '"q_ask": 0.1, "q_recommend": 0.6, "q_chitchat": 0.0, '
                    '"hint": "recommend now"}')
        if 'You are the Planner of SCCRS' in text:
            return '{"action": "recommend"}'
        if 'Re-rank the candidate' in text:                  # SCCRS rec agent
            return '{"ranking": [0, 1, 2]}'
        if 'You are the Responder' in text:
            return 'You might enjoy these picks.'
        if 'Socratic Asking Agent' in text:
            return '{"response": "What kind of humor makes you laugh most?"}'
        if 'Chit-Chatting Agent' in text:
            return '{"response": "Movies are great!"}'
        if 'archiving a historical dialogue' in text:        # exp_bank.py
            return '{"actions": ["ask", "recommend"], "reward": 0.8}'
        if text.startswith('Pretend you are a'):                 # debaters
            return ('The user likes comedies.\n####\n'
                    '1. Police Academy (1984)\n2. Super Troopers (2001)\n3. Fight Club')
        if text.startswith('You are a judge'):                   # critic
            return ('Debater 1 corrected the list.\n####\n'
                    'Police Academy (1984)####2\nSuper Troopers (2001)####1\nFight Club####0')
        if 'Infer the user' in text:                             # info reflection
            return '{"current_demand": {"genre": "comedy"}, "browsing_history": ["Super Troopers (2001)"]}'
        if 'The last recommendation was rejected' in text:       # strategy reflection
            return ('{"suggestions": {"ask": ["ask genre"], "recommend": '
                    '["prefer comedies"], "chitchat": []}, '
                    '"corrective_experiences": ["recommend earlier"]}')
        if 'Asking Agent' in text:
            return '{"response": "Which genre do you like?"}'
        if 'Recommending Agent' in text:
            return '{"response": "You might like these comedies."}'
        if 'Chit-chat Agent' in text:
            return '{"response": "Comedies are great!"}'
        if 'Planner Agent' in text:
            return '{"selected_id": 1}'
        return 'What genre do you like?'


def run_case(method, save_dir, exp_k=0, exp_file=None, **extra):
    if os.path.isdir(save_dir):
        shutil.rmtree(save_dir)
    fields = dict(
        dataset='redial_eval', method=method, turn_num=3,
        backend='ollama', model=None, sim_backend=None, sim_model=None,
        seeker_role_guard=True, think=False,
        data_root=config.DATA_ROOT,
        save_dir=save_dir, limit=2, seed=42, exp_k=exp_k, exp_file=exp_file,
        bank_file=None, bank_k=3, sccrs_no_sa=False, sccrs_no_er=False,
        sccrs_session_cap=10, extract_entities=False)
    fields.update(extra)
    args = types.SimpleNamespace(**fields)
    simulate.run(args)
    files = sorted(os.listdir(save_dir))
    assert len(files) == 2, f'{method}: expected 2 dialogues, got {len(files)}'
    report = evaluate.evaluate(save_dir, simulate.data_mod.Bundle(
        args.data_root, 'redial').entity2id, args.turn_num)
    print(f'[smoke] {method}: {report}')
    return report


def main():
    simulate.make_llm = lambda *a, **k: FakeLLM()

    # regression guard: recall is label-wise, hit_rate dialogue-wise
    from core.metrics import RecMetric
    rm = RecMetric()
    rm.evaluate([1, 2, 3], [2, 9])   # 1 of 2 labels in top-3, dialog hits
    rm.evaluate([7, 8], [9])         # no hit
    rep = rm.report()
    assert abs(rep['recall@3'] - 1 / 3) < 1e-9, rep
    assert abs(rep['hit_rate@3'] - 0.5) < 1e-9, rep

    # tiny experience file for the CRAVE-with-exp case
    os.makedirs('exp', exist_ok=True)
    exp_path = os.path.join('exp', 'smoke_exp.jsonl')
    with open(exp_path, 'w', encoding='utf-8') as f:
        f.write('{"context": "user: I like comedy", "gt": ["Police Academy (1984)"], '
                '"exp": "Recommend popular comedies."}\n')

    # tiny experience bank for the SCCRS case
    bank_path = os.path.join('exp', 'smoke_bank.jsonl')
    with open(bank_path, 'w', encoding='utf-8') as f:
        f.write('{"context": "user: I like comedy movies\\nassistant: What kind?", '
                '"traj": ["ask", "recommend"], "reward": 0.9, "success": true}\n')

    for method in ['macrs', 'crave_cot', 'crave_dca']:
        run_case(method, os.path.join('save_smoke', method))
    run_case('crave_cot', os.path.join('save_smoke', 'crave_cot_exp'),
             exp_k=1, exp_file=exp_path)
    run_case('sccrs', os.path.join('save_smoke', 'sccrs'), bank_file=bank_path)
    run_case('sccrs', os.path.join('save_smoke', 'sccrs_no_er'),
             bank_file=bank_path, sccrs_no_er=True)
    run_case('sccrs', os.path.join('save_smoke', 'sccrs_no_sa'),
             bank_file=bank_path, sccrs_no_sa=True)

    print('[smoke] all methods passed end-to-end.')


if __name__ == '__main__':
    main()

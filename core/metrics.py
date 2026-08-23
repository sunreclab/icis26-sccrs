"""Evaluation metrics for simulated dialogues.

  * recall@{1,3,5} / hit_rate@{1,3,5}  on the final recommendation ranking
  * success_rate@{5,10,15}, average_turns, average_turns_all
    (one turn = ONE assistant/system reply, seed-context replies included)
"""
import math


class RecMetric:
    """Label-wise recall (official iEvaLM accounting) + dialogue-level hit-rate."""

    def __init__(self, k_list=(1, 3, 5)):
        self.k_list = k_list
        self.reset()

    def reset(self):
        self.metric = {f'{m}@{k}': 0 for m in ('recall', 'hit_rate')
                       for k in self.k_list}
        self.metric['count'] = 0        # ground-truth labels (recall denominator)
        self.metric['n_dialogs'] = 0    # dialogues (hit_rate denominator)

    def evaluate(self, preds, labels):
        labels = [label for label in labels if label != -100]
        self.metric['count'] += len(labels)
        self.metric['n_dialogs'] += 1
        for label in labels:
            for k in self.k_list:
                if label in preds[:k]:
                    self.metric[f'recall@{k}'] += 1
        for k in self.k_list:
            if any(label in preds[:k] for label in labels):
                self.metric[f'hit_rate@{k}'] += 1

    def report(self):
        out = {}
        for key, value in self.metric.items():
            if key in ('count', 'n_dialogs'):
                out[key] = value
            elif key.startswith('hit_rate'):
                out[key] = value / self.metric['n_dialogs'] \
                    if self.metric['n_dialogs'] else 0.0
            else:
                out[key] = value / self.metric['count'] \
                    if self.metric['count'] else 0.0
        return out


class DialogMetric:
    """Success rate at turn thresholds and average turns to success."""

    def __init__(self, turn_thresholds=(5, 10, 15)):
        self.turn_thresholds = turn_thresholds
        self.n_dialogs = 0
        self.n_success = 0
        self.success_within = {t: 0 for t in turn_thresholds}
        self.turns_sum_success = 0
        self.turns_sum_all = 0

    def evaluate(self, success_turn, actual_turns):
        """``success_turn``: 1-based turn of first acceptance, or None."""
        self.n_dialogs += 1
        self.turns_sum_all += actual_turns
        if success_turn is not None:
            self.n_success += 1
            self.turns_sum_success += actual_turns
            for t in self.turn_thresholds:
                if success_turn <= t:
                    self.success_within[t] += 1

    def report(self):
        report = {f'success_rate@{t}': self.success_within[t] / self.n_dialogs
                  for t in self.turn_thresholds} if self.n_dialogs else {}
        report['average_turns'] = (self.turns_sum_success / self.n_success
                                   if self.n_success else float('nan'))
        report['average_turns_all'] = (self.turns_sum_all / self.n_dialogs
                                       if self.n_dialogs else float('nan'))
        report['n_dialogs'] = self.n_dialogs
        report['n_success'] = self.n_success
        return report

"""Dataset access for the iEvaLM ReDial / OpenDialKG corpora.

Loads entity2id.json / id2info.json and the *_eval splits under ``data/``,
and provides the BM25 catalog retrieval used as MACRS's external recommender
plus title->entity matching utils.
"""
import json
import os
import re

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz, process

YEAR_PATTERN = re.compile(r'\(\d+\)')


class Bundle:
    """Everything needed about one dataset (redial / opendialkg)."""

    def __init__(self, data_root, kg_dataset):
        self.kg_dataset = kg_dataset
        base = os.path.join(data_root, kg_dataset)
        with open(os.path.join(base, 'entity2id.json'), encoding='utf-8') as f:
            self.entity2id = json.load(f)
        with open(os.path.join(base, 'id2info.json'), encoding='utf-8') as f:
            self.id2info = json.load(f)

        self.id2entity = {int(v): k for k, v in self.entity2id.items()}
        self.entity_list = list(self.entity2id.keys())
        self.name2id = {info['name']: k for k, info in self.id2info.items()}
        self.id2entityid = {
            iid: self.entity2id[info['name']]
            for iid, info in self.id2info.items() if info['name'] in self.entity2id
        }
        self.entityid2itemid = {eid: iid for iid, eid in self.id2entityid.items()}

        if kg_dataset == 'redial':
            self.attr_list = ['genre', 'star', 'director']
            self.item_with_year = True
            self.domain_word = 'movie'
            self.domain_hint = ''
        else:  # opendialkg
            self.attr_list = ['genre', 'actor', 'director', 'writer']
            self.item_with_year = False
            self.domain_word = 'item'
            # multi-category catalog: keep agents category-agnostic
            self.domain_hint = ('The catalog spans multiple categories: movies, '
                                'books, TV shows, music and more. The user may '
                                'ask for any category; unless a category is '
                                'explicitly stated, do not assume movies.')

        # normalized-name lookup for fast exact matching
        self._norm2ids = {}
        for iid, info in self.id2info.items():
            self._norm2ids.setdefault(norm_title(info['name']), []).append(iid)

        self._bm25 = None

    def item_text(self, item_id):
        info = self.id2info[item_id]
        parts = [f'Title: {info["name"]}']
        for attr in self.attr_list:
            if attr not in info:
                continue
            value = info[attr]
            value = ', '.join(value) if isinstance(value, list) else value
            parts.append(f'{attr.capitalize()}: {value}')
        return '; '.join(parts)

    def entity_text(self, entity_id):
        """Rich text for an entity id (falls back to its bare name)."""
        item_id = self.entityid2itemid.get(entity_id)
        if item_id is not None:
            return self.item_text(item_id)
        return f'Title: {self.id2entity.get(entity_id, entity_id)}'

    def _build_bm25(self):
        self._bm25_ids = list(self.id2info.keys())
        corpus = [tokenize(self.item_text(i)) for i in self._bm25_ids]
        self._bm25 = BM25Okapi(corpus)

    def retrieve(self, query, k=10, exclude=()):
        """Rank catalog items for a free-text query. Returns entity ids."""
        if self._bm25 is None:
            self._build_bm25()
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        exclude = set(exclude)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            item_id = self._bm25_ids[i]
            if item_id in self.id2entityid and item_id not in exclude:
                out.append(self.id2entityid[item_id])
            if len(out) >= k:
                break
        return out

    def match_titles(self, titles, fuzzy=True):
        """Map generated titles to entity ids (exact -> normalized -> fuzzy)."""
        matched = []
        for title in titles:
            raw = del_numbering(del_space(remove_quotes(title.strip()))).strip()
            if not raw:
                continue
            variants = [remove_quotes(raw)]
            stripped = remove_quotes(del_parentheses(raw)).strip()
            if stripped and stripped not in variants:
                variants.append(stripped)
            eid = None
            for name in variants:
                eid = self._match_one(name, fuzzy)
                if eid is not None:
                    break
            if eid is not None and eid not in matched:
                matched.append(eid)
        return matched

    def _match_one(self, name, fuzzy=True):
        if name in self.entity2id:
            return self.entity2id[name]
        if name in self.name2id:
            return self.id2entityid.get(self.name2id[name])
        cand = self._norm2ids.get(norm_title(name))
        if cand and cand[0] in self.id2entityid:
            return self.id2entityid[cand[0]]
        if fuzzy:
            hit = process.extractOne(name, self.entity_list, scorer=fuzz.WRatio,
                                     score_cutoff=90, processor=None)
            if hit is not None:
                return self.entity2id[hit[0]]
        return None

    def get_entity(self, text):
        """Entity extraction (official iEvaLM get_entity)."""
        extractions = process.extract(text, self.entity_list, scorer=fuzz.WRatio, limit=20)
        return [e[0] for e in extractions if e[1] >= 90]


def load_dialogs(data_root, dataset):
    """Load an iEvaLM *_eval split. Returns {dialog_id: data}."""
    path = os.path.join(data_root, dataset, 'test_data_processed.jsonl')
    dialog_id2data = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = json.loads(line)
            dialog_id = f"{line['dialog_id']}_{line['turn_id']}"
            dialog_id2data[dialog_id] = line
    return dialog_id2data


def load_train_dialogs(data_root, dataset, split='train'):
    path = os.path.join(data_root, dataset, f'{split}_data_processed.jsonl')
    data_list = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            data_list.append(json.loads(line))
    return data_list


def del_parentheses(text):
    return re.sub(r"\([^()]*\)", "", text)


def del_space(text):
    return re.sub(r"\s+", " ", text).strip()


def del_numbering(text):
    return re.sub(r"^(?:\d+[\.\)、]?\s*[\-\—\–]?\s*)?", "", text)


def remove_quotes(s):
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def remove_duplicates(lst):
    seen, out = set(), []
    for item in lst:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def clean_title(title):
    """Normalize one generated recommendation line to a bare title."""
    title = del_numbering(del_space(del_parentheses(remove_quotes(title.strip()))))
    return remove_quotes(title).strip()


def norm_title(name):
    return YEAR_PATTERN.sub('', name).lower().strip()


def tokenize(text):
    return re.sub(r'\W', ' ', text.lower()).split()


def context_str(conv_dict):
    """Render a dialogue context as a CRAVE-style transcript."""
    lines = []
    for i, text in enumerate(conv_dict['context']):
        if not text:
            continue
        role = 'user' if i % 2 == 0 else 'assistant'
        lines.append(f'{role}: {text}')
    return '\n'.join(lines)

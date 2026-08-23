"""SCCRS (Socratic Collaborative CRS) reproduced on the iEvaLM protocol.

Every formal concept of Algorithm 1 (Appendix A of the SCCRS paper) is realized
through LLM agents: Critic (belief/Q-values/intent query), Planner (ask /
recommend / chitchat), Worker (Socratic Asking / Chit-Chat / Recommending
agents), BM25 experience-bank retrieval + LLM re-ranking, and a Responder.
Ablations: ``no_sa`` (direct asking) and ``no_er`` (no experience retrieval).
"""
import json
import os
import re

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz

from core import config
from core.data import context_str, tokenize
from core.llm import _extract_json
from methods.base import BaseMethod

ACTIONS = ('ask', 'recommend', 'chitchat')

CANDIDATE_POOL = 100        # |Rec(u)| BM25 recall width
RERANK_WINDOW = 30          # candidates shown to the Recommending Agent
SESSION_BANK_CAP = 500      # max online expansions per run (compute budget)
HARVEST_MIN_WORDS = 3       # skip fuzzy entity harvesting on tiny utterances
HARVEST_TOKEN_RATIO = 85    # word-overlap gate (see _harvest_entities)
SESSION_ENTITY_CAP = 5      # max session-mentioned entities injected per turn
_YEAR_PATTERN = re.compile(r'\(\d+\)')   # year suffixes break the word-overlap gate

CRITIC_PROMPT = (
    "You are the Critic of a {domain} conversational recommender system (SCCRS).\n"
    "{domain_hint}"
    "Assess the user's latent state and, by analyzing the retrieved collaborative experiences, "
    "estimate the value of each candidate action so the Planner can act on evidence.\n"
    "Dialogue history:\n{history}\n"
    "Latest user utterance: {observation}\n"
    "Retrieved collaborative experiences (context | action trajectory | reward):\n{experiences}\n"
    "Respond ONLY with JSON with these fields:\n"
    "\"intent_clarity\": float in [0,1];\n"
    "\"preference_confidence\": float in [0,1];\n"
    "\"interaction_satisfaction\": float in [0,1];\n"
    "\"turn_reward\": float in [-1,1] (how productive the latest utterance is for reaching a successful recommendation);\n"
    "\"ask_gain\": float in [0,1] (the expected intent-clarity gain of asking ONE more Socratic question now; "
    "low when the intent is already clear, so the Planner can weigh it against the cost of spending a turn);\n"
    "\"intent_query\": a short free-text search query capturing the user's current {domain} intent, used to recall candidate items;\n"
    "\"candidate_titles\": a JSON list of up to 8 specific {domain} titles that plausibly match the current intent "
    "(mentioned in the dialogue or drawn from your own knowledge), most plausible first;\n"
    "\"recent_user_informativeness\": float in [0,1] (how much NEW preference information the user's most recent "
    "replies actually provided; close to 0 for refusals, apologies or repetitions);\n"
    "\"q_ask\", \"q_recommend\", \"q_chitchat\": floats (expected value of taking each action now);\n"
    "\"hint\": a short strategic hint for the Planner.\n"
    "For the q_* fields, estimate Q(a_t | N_t, E_t): weigh actions that led to high rewards in similar "
    "retrieved experiences more heavily; if no retrieved experience is relevant, rely on the belief state."
)

PLANNER_PROMPT = (
    "You are the Planner of SCCRS. Select exactly one meta-action for this turn.\n"
    "Actions: 'ask' (Socratic intent elicitation; prefer it while intent is vague), "
    "'recommend' (when preference confidence is sufficient), "
    "'chitchat' (rapport maintenance and light topic exploration).\n"
    "Dialogue history:\n{history}\n"
    "Critic belief state: {belief}\n"
    "Turn reward estimate: {reward}\n"
    "Session budget: turn {turn_count}/{max_turns}; Socratic questions asked so far: {questions_asked}.\n"
    "Efficiency principle (value-of-information stopping): questioning has diminishing marginal "
    "returns. Choose 'ask' only if the expected intent-clarity gain (the Critic's ask_gain) "
    "outweighs the opportunity cost of spending a turn before recommending; as intent_clarity and "
    "preference_confidence rise or the turn budget shrinks, favor 'recommend' (ask-until-clear, "
    "then exploit).\n"
    "Information-gain guard: if recent_user_informativeness is low (the user's recent replies carried "
    "little or no new preference information), further questioning has near-zero expected gain whatever "
    "the remaining vagueness -- prefer 'recommend' and act on the current belief.\n"
    "{gradient}"
    "{hint}"
    "Respond ONLY with JSON: {{\"action\": \"ask\"|\"recommend\"|\"chitchat\", \"reason\": str}}"
)

GRADIENT_SECTION = (
    "Pseudo-strategy gradient (advantage of each action over the baseline; "
    "shift probability mass toward positive actions): {grad}\n"
)

SOCRATIC_ASK_PROMPT = (
    "You are the Socratic Asking Agent of SCCRS.\n"
    "{domain_hint}"
    "Use Socratic questioning to collaboratively clarify the user's vague intent so as to maximize "
    "the expected reduction of intent uncertainty. A question is Socratic only if it satisfies ALL "
    "of these rubric criteria:\n"
    "1. Grounded: it picks up and references what the user SAID MOST RECENTLY, continuing that thread;\n"
    "2. Targets the vaguest dimension: inspect the belief state and probe the aspect of the intent "
    "whose clarity/confidence is LOWEST;\n"
    "3. Maieutic (eliciting, not slot-filling): probe the reasons, assumptions or trade-offs BEHIND "
    "the user's stated preferences (e.g. what they liked about a mentioned {domain}, or what they "
    "assume about it), instead of requesting a new attribute value;\n"
    "4. Open and non-leading: open-ended, without presuming any answer;\n"
    "5. No premature commitment: does not imply or mention any specific item to recommend.\n"
    "Belief state: {belief}\nStrategic hint: {hint}\n"
    "Dialogue history:\n{history}\n"
    "Ask ONE Socratic question. Respond ONLY with JSON: {{\"response\": str}}"
)

DIRECT_ASK_PROMPT = (
    "You are the Asking Agent of a {domain} recommender.\n"
    "{domain_hint}"
    "Ask ONE direct question about a concrete {domain} attribute (e.g., {attrs}).\n"
    "Belief state: {belief}\nStrategic hint: {hint}\n"
    "Dialogue history:\n{history}\n"
    "Respond ONLY with JSON: {{\"response\": str}}"
)

CHITCHAT_PROMPT = (
    "You are the Chit-Chatting Agent of SCCRS.\n"
    "{domain_hint}"
    "Maintain rapport and lightly explore {domain} topics to keep the user engaged, "
    "without pressing for hard preference statements.\n"
    "Belief state: {belief}\nStrategic hint: {hint}\n"
    "Dialogue history:\n{history}\n"
    "Respond ONLY with JSON: {{\"response\": str}}"
)

RERANK_PROMPT = (
    "You are the Recommending Agent of SCCRS. Re-rank the candidate {domain}s recalled by the base "
    "recommender for the user's current intent (I_can = query(q, Rec(u))).\n"
    "{domain_hint}"
    "Dialogue history:\n{history}\n"
    "Belief state: {belief}\nStrategic hint: {hint}\n"
    "Candidates (index: description):\n{candidates}\n"
    "Respond ONLY with JSON: {{\"ranking\": [candidate indices sorted from most to least relevant], \"reason\": str}}"
)

RECOMMEND_TALK_PROMPT = (
    "You are the Recommending Agent of SCCRS. Present the current best candidates to the user in ONE "
    "or TWO natural conversational sentences: name the top candidates and briefly say why they fit "
    "the user's intent. Do not list indices and do not output JSON in the response text.\n"
    "{domain_hint}"
    "Belief state: {belief}\nStrategic hint: {hint}\n"
    "Top candidates:\n{candidates}\n"
    "Dialogue history:\n{history}\n"
    "Respond ONLY with JSON: {{\"response\": str}}"
)

RESPONDER_PROMPT = (
    "You are the Responder of SCCRS. Rewrite the selected agent's output into the final reply to the "
    "user: adapt the linguistic style to the user state and keep contextual coherence. "
    "Do not add new facts or items.\n"
    "User state (belief): {belief}\n"
    "Executed action: {action}\n"
    "Agent output: {output}\n"
    "Respond with ONLY the final reply text."
)

SESSION_REWARD_PROMPT = (
    "You are the Critic of SCCRS scoring a finished {domain} recommendation session so it can be "
    "stored as a collaborative experience.\n"
    "Dialogue trajectory:\n{trajectory}\n"
    "Outcome: {outcome} after {turns}/{max_turns} turns.\n"
    "Assign a session reward in [0,1] reflecting recommendation success, dialogue efficiency and the "
    "quality of preference elicitation.\n"
    "Respond ONLY with JSON: {{\"reward\": float}}"
)


# ---------------------------------------------------------------------------
# experience bank E = {(c_i, tau_i, r_i)} with top-K retrieval (Eq. 5)
# ---------------------------------------------------------------------------
class ExperienceBank:
    def __init__(self, path=None):
        self.entries = []
        if path and os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                for line in f:
                    self.entries.append(json.loads(line))
        self._dirty = bool(self.entries)

    def add(self, context, traj, reward, success):
        """Online bank expansion (Algorithm 1, lines 26-29)."""
        self.entries.append({'context': context, 'traj': traj,
                             'reward': reward, 'success': success})
        self._dirty = True

    def retrieve(self, query, k):
        """Top-K intent-aligned trajectory sampling. Returns [(weight, entry)]."""
        if not self.entries or k <= 0:
            return []
        if self._dirty:
            self._bm25 = BM25Okapi([tokenize(e['context']) for e in self.entries])
            self._dirty = False
        scores = self._bm25.get_scores(tokenize(query))
        idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(scores[i], self.entries[i]) for i in idx if scores[i] > 0]


# ---------------------------------------------------------------------------
# SCCRS method
# ---------------------------------------------------------------------------
class SCCRS(BaseMethod):
    # The exposed ranking is capped by the protocol (config.REC_LIST_TOPK)
    # in simulate.py / interactive.py: success detection, the fallback
    # listing and the saved rec_items all use the same top-K window for
    # every method, so cross-method comparison is fair. The full internal
    # ranking stays in _cache_ranks for the Recommending Agent.

    def __init__(self, bundle, llm, bank_file=None, bank_k=3,
                 use_sa=True, use_er=True, session_cap=SESSION_BANK_CAP,
                 max_turns=None):
        super().__init__(bundle, llm)
        self.name = 'sccrs'
        self.domain = bundle.domain_word
        self.attrs = ', '.join(bundle.attr_list)
        # multi-category catalog hint ('' for redial): injected into agent
        # prompts so vague requests are not silently defaulted to movies
        self.domain_hint = getattr(bundle, 'domain_hint', '')
        self.bank = ExperienceBank(bank_file)
        self.bank_file = bank_file
        self.bank_k = bank_k
        self.use_sa = use_sa          # ablation: w/o Socratic Asking
        self.use_er = use_er          # ablation: w/o Experience Retrieval
        self.session_cap = session_cap
        self.max_turns = max_turns or config.MAX_TURNS  # session budget (VOI stopping)
        self.online_added = 0
        self.reset()

    def _domain_hint_line(self):
        """Prompt line describing the catalog's category scope ('' for
        single-category catalogs like redial, so redial prompts are untouched)."""
        return f'Note: {self.domain_hint}\n' if self.domain_hint else ''

    def reset(self):
        self._cache_key = None
        self._cache_ranks = []
        self._cache_response = ''
        self._context_text = ''
        self.acts = []                # trajectory tau of executed meta-actions
        self.session_entities = []    # item entities mentioned so far (knowledge bridge)
        self._harvested = set()

    # -- turn pipeline (Algorithm 1, lines 3-19; cached per context length) --
    def _process_turn(self, conv_dict, turn_idx):
        key = len(conv_dict['context'])
        if self._cache_key == key:
            return
        self._context_text = context_str(conv_dict)
        history = self._context_text
        observation = conv_dict['context'][-1] if conv_dict['context'] else ''

        # --- harvest item entities mentioned in any utterance (knowledge bridge:
        #     what the agents can say, the recommender can also rank) ---
        for utterance in conv_dict['context']:
            if isinstance(utterance, str) and utterance not in self._harvested:
                self._harvested.add(utterance)
                self.session_entities.extend(self._harvest_entities(utterance))

        # --- Critic: experience retrieval + state assessment + Q-values ---
        retrieved = self.bank.retrieve(self._context_text, self.bank_k) \
            if self.use_er else []
        self._trace('BANK', f'experience bank -> {len(retrieved)} similar '
                    'experiences retrieved (BM25 over dialogue context)',
                    weights=[round(w, 2) for w, _ in retrieved])
        belief = self._critic(history, observation, retrieved)
        self._trace('CRITIC', 'Critic (LLM) assessed dialogue state + retrieved '
                    'experiences -> belief state passed to Planner & Workers',
                    intent_clarity=belief['intent_clarity'],
                    preference_confidence=belief['preference_confidence'],
                    intent_query=str(belief.get('intent_query', ''))[:100],
                    candidate_titles=belief.get('candidate_titles', [])[:5],
                    informativeness=belief.get('recent_user_informativeness'))
        q_values = {a: self._num(belief.get(f'q_{a}'), 0.0) for a in ACTIONS}
        baseline = sum(q_values.values()) / len(q_values)
        gradient = {a: round(v - baseline, 4) for a, v in q_values.items()}
        grad_str = json.dumps(gradient) if self.use_er and retrieved else ''
        self._trace('CRITIC-Q', 'pseudo Q-values -> policy gradient signal -> Planner',
                    q_values=q_values, gradient=gradient)

        # --- Planner: high-level action selection (budget-aware, VOI stopping) ---
        questions_asked = sum(1 for a in self.acts if a == 'ask')
        action = self._planner(history, belief, belief.get('turn_reward', 0.0),
                               grad_str, belief.get('hint', ''), gradient,
                               turn_idx, questions_asked)
        # absolute turn number (one turn = one system reply, seed replies
        # included): on the final turn of the whole session there is no time
        # left to use an answer to a question
        if self.seed_turns_count + turn_idx + 1 >= self.max_turns:
            action = 'recommend'
        self._trace('PLANNER', f'Planner (LLM, belief + gradient + budget) '
                    f'selected meta-action "{action}" -> routed to Worker({action})',
                    action=action, questions_asked=questions_asked,
                    turn=self.seed_turns_count + turn_idx + 1,
                    max_turns=self.max_turns)

        # --- Ranking: I_can = query(q, Rec(u)) with LLM-derived intent query ---
        # (computed before the worker so the recommend utterance can reference
        # the current top candidates)
        hint = belief.get('hint', '') or json.dumps(gradient)
        intent_query = str(belief.get('intent_query', '')).strip() or self._context_text
        self._cache_ranks = self._candidate_ranking(intent_query, history, belief, hint)

        # --- Worker: specialized agent execution ---
        if action == 'ask':
            output = self._worker_ask(history, belief, hint)
        elif action == 'chitchat':
            output = self._worker_chitchat(history, belief, hint)
        else:
            output = self._worker_recommend(history, belief, hint)
        self._trace('WORKER', f'Worker({action}) produced draft -> Responder',
                    draft=output[:200])

        # --- Responder: contextual response generation ---
        self._cache_response = self._responder(action, output, belief)
        self._trace('RESPONDER', 'Responder polished draft -> sent to user',
                    response=self._cache_response[:200])

        self.acts.append(action)
        self._cache_key = key

    @staticmethod
    def _num(value, default):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _harvest_entities(self, utterance):
        """Knowledge-bridge entity harvesting, deliberately STRICTER than the
        official bundle.get_entity: WRatio >= 90 on short utterances yields
        garbage entities (e.g. 'no' -> 'Pinocchio (1967)', 'i want a shocking
        movie' -> 'Snowden (2016)'), and injected entities are placed at the
        FRONT of the ranking pool. Keep the official WRatio threshold (it
        still catches real mentions like 'Ghostbusters' vs 'Ghostbusters
        (1984)') but add a minimum utterance length and a word-overlap gate
        (token_set_ratio) so matches must share actual words."""
        if len(utterance.split()) < HARVEST_MIN_WORDS:
            return []
        # full scan with symmetric scoring: the one-sided extract limit-20
        # shortlist drops year-suffixed titles whose WRatio is diluted by the
        # year (e.g. "There's Something About Mary" in a longer utterance)
        bare_utterance = utterance.lower()
        harvested = []
        for entity in self.bundle.entity_list:
            bare_entity = _YEAR_PATTERN.sub('', entity).lower().strip()
            score = max(fuzz.WRatio(bare_utterance, entity),
                        fuzz.WRatio(bare_utterance, bare_entity),
                        fuzz.WRatio(bare_entity, bare_utterance))
            if score >= config.FUZZY_THRESHOLD and fuzz.token_set_ratio(
                    bare_utterance, bare_entity) >= HARVEST_TOKEN_RATIO:
                harvested.append(entity)
        return harvested[:SESSION_ENTITY_CAP]

    @staticmethod
    def _dict(resp):
        """Coerce an LLM JSON response to a dict (real LLMs sometimes emit
        bare lists or strings instead of the requested object)."""
        return resp if isinstance(resp, dict) else {}

    def _ask_json_robust(self, prompt, stage):
        """JSON call with a reasoning-safe token budget, one retry, and a
        visible trace on parse failure -- a silent {} lets the agent degrade
        to defaults unnoticed (gpt-oss reasoning tokens can truncate the
        reply mid-JSON, which is exactly what CRITIC-PARSE-FAIL exposes)."""
        raw = ''
        for attempt in (1, 2):
            raw = self.llm.ask(None, prompt,
                               max_tokens=config.SCCRS_JSON_MAX_TOKENS)
            parsed = _extract_json(raw)
            if isinstance(parsed, dict) and parsed:
                return parsed
            self._trace(f'{stage}-PARSE-FAIL',
                        f'attempt {attempt}: reply is not a usable JSON object; '
                        + ('retrying once' if attempt == 1
                           else 'falling back to defaults'),
                        raw_head=raw[:150])
        return {}

    # -- Critic ----------------------------------------------------------------
    def _critic(self, history, observation, retrieved):
        exp_lines = []
        for weight, e in retrieved:
            exp_lines.append(f"[w={weight:.2f}] {e['context'][-300:]} | "
                             f"trajectory={e.get('traj')} | reward={e.get('reward')}")
        prompt = CRITIC_PROMPT.format(
            domain=self.domain, domain_hint=self._domain_hint_line(),
            history=history, observation=observation,
            experiences='\n'.join(exp_lines) if exp_lines else '(none)')
        belief = self._ask_json_robust(prompt, 'CRITIC')
        for field, default in (('intent_clarity', 0.5), ('preference_confidence', 0.5),
                               ('interaction_satisfaction', 0.5), ('turn_reward', 0.0),
                               ('ask_gain', 0.5), ('recent_user_informativeness', 0.5)):
            belief[field] = self._num(belief.get(field), default)
        belief.setdefault('hint', '')
        belief.setdefault('intent_query', '')
        titles = belief.get('candidate_titles')
        belief['candidate_titles'] = titles if isinstance(titles, list) else []
        return belief

    # -- Planner ---------------------------------------------------------------
    def _planner(self, history, belief, reward, grad_str, hint, gradient,
                 turn_idx, questions_asked):
        gradient_txt = GRADIENT_SECTION.format(grad=grad_str) if grad_str else ''
        hint_line = f"Strategic hint from the Critic: {hint}\n" if hint else ''
        prompt = PLANNER_PROMPT.format(history=history, belief=json.dumps(belief),
                                       reward=reward, gradient=gradient_txt, hint=hint_line,
                                       turn_count=self.seed_turns_count + turn_idx + 1,
                                       max_turns=self.max_turns,
                                       questions_asked=questions_asked)
        plan = self._ask_json_robust(prompt, 'PLANNER')
        action = str(plan.get('action', '')).lower().strip()
        if action not in ACTIONS:
            # principled fallback: ascend the pseudo-gradient (strategy-space
            # gradient step), rather than an arbitrary rule
            action = max(gradient, key=gradient.get) if gradient else 'recommend'
        return action

    # -- Worker agents -----------------------------------------------------------
    def _ask_json(self, prompt, stage, fallback):
        resp = self._ask_json_robust(prompt, stage)
        text = str(resp.get('response', '')).strip()
        if not text:
            self._trace(f'{stage}-FALLBACK',
                        'worker JSON missing "response" -> canned fallback spoken',
                        fallback=fallback)
            return fallback
        return text

    def _recommend_fallback(self):
        """Distinct fallback for the Recommending Agent: speak the current top
        candidates instead of asking back (the old shared fallback made a
        recommend-route failure indistinguishable from an ask)."""
        top = [self.bundle.id2entity[c] for c in self._cache_ranks[:3]
               if c in self.bundle.id2entity]
        if not top:
            return 'I could not find matching items yet; could you tell me more?'
        return 'Based on what you told me, you might like: ' + ', '.join(top)

    def _worker_ask(self, history, belief, hint):
        template = SOCRATIC_ASK_PROMPT if self.use_sa else DIRECT_ASK_PROMPT
        prompt = template.format(domain=self.domain, domain_hint=self._domain_hint_line(),
                                 attrs=self.attrs,
                                 belief=json.dumps(belief), hint=hint, history=history)
        return self._ask_json(prompt, 'WORKER(ask)',
                              'Could you tell me more about what you are looking for?')

    def _worker_chitchat(self, history, belief, hint):
        prompt = CHITCHAT_PROMPT.format(domain=self.domain, domain_hint=self._domain_hint_line(),
                                        belief=json.dumps(belief),
                                        hint=hint, history=history)
        return self._ask_json(prompt, 'WORKER(chitchat)',
                              'Happy to help! What kind of things do you usually enjoy?')

    def _worker_recommend(self, history, belief, hint):
        top = '\n'.join(f'- {self.bundle.entity_text(c)}'
                        for c in self._cache_ranks[:5])
        prompt = RECOMMEND_TALK_PROMPT.format(
            domain_hint=self._domain_hint_line(),
            belief=json.dumps(belief), hint=hint, candidates=top or '(none yet)',
            history=history)
        return self._ask_json(prompt, 'WORKER(recommend)', self._recommend_fallback())

    # -- candidate ranking I_can = query(q, Rec(u)) ------------------------------
    def _candidates(self, query, history):
        # no ground-truth filtering: like the official LLM CRS, the target can
        # only surface via the model's own knowledge of the dialogue.
        # Multi-query fusion: the distilled intent query plus the raw dialogue
        # text (which keeps concrete titles/attributes a distilled query drops).
        pool = self.bundle.retrieve(query, k=CANDIDATE_POOL)
        for cand in self.bundle.retrieve(history, k=CANDIDATE_POOL):
            if cand not in pool:
                pool.append(cand)
        return pool

    def _candidate_ranking(self, query, history, belief, hint):
        candidates = self._candidates(query, history)
        # knowledge bridge: titles proposed by the Critic (parametric knowledge)
        # and item entities mentioned anywhere in the session are injected at
        # the front, so what the agents can say the recommender can also rank
        injected = self.bundle.match_titles(
            [str(t) for t in belief.get('candidate_titles', []) if str(t).strip()])
        injected += [self.bundle.entity2id[name]
                     for name in self.session_entities[-SESSION_ENTITY_CAP:]
                     if name in self.bundle.entity2id]
        injected = [c for c in dict.fromkeys(injected)
                    if c in self.bundle.entityid2itemid]
        candidates = injected + [c for c in candidates if c not in injected]
        if not candidates:
            return []
        window = candidates[:RERANK_WINDOW]
        self._trace('RANKING', f'BM25 candidate pool ({len(candidates)}) + knowledge '
                    f'bridge ({len(injected)} injected from Critic titles / session '
                    f'entities) -> top-{len(window)} reranked by LLM',
                    intent_query=query[:100],
                    injected=[self.bundle.id2entity.get(c, str(c)) for c in injected[:5]])
        prompt = RERANK_PROMPT.format(
            domain=self.domain, domain_hint=self._domain_hint_line(),
            history=history, belief=json.dumps(belief),
            hint=hint, candidates='\n'.join(
                f'{i}: {self.bundle.entity_text(c)}' for i, c in enumerate(window)))
        resp = self.llm.ask_json(None, prompt,
                                 max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        # real LLMs sometimes answer with the bare list instead of the object
        ranking = resp if isinstance(resp, list) \
            else self._dict(resp).get('ranking', [])
        order = [window[int(i)] for i in ranking
                 if str(i).lstrip('-').isdigit() and 0 <= int(i) < len(window)]
        order = [c for c in dict.fromkeys(order) if c in window]
        return order + [c for c in candidates if c not in order]

    # -- Responder ---------------------------------------------------------------
    def _responder(self, action, output, belief):
        prompt = RESPONDER_PROMPT.format(belief=json.dumps(belief),
                                         action=action, output=output)
        text = self.llm.ask(None, prompt)
        return text.strip() or output

    # -- official method API ------------------------------------------------------
    @staticmethod
    def _turn_index(conv_dict):
        """1-based recommender turn number implied by the context length."""
        return max(len(conv_dict['context']) - 1, 0) // 2

    def get_rec(self, conv_dict):
        self._process_turn(conv_dict, self._turn_index(conv_dict))
        # full internal ranking; the protocol caps the exposed list at
        # config.REC_LIST_TOPK (fair unified success window across methods)
        return [self._cache_ranks], self.rec_labels(conv_dict)

    def get_conv(self, conv_dict):
        self._process_turn(conv_dict, self._turn_index(conv_dict))
        return self._cache_response

    # -- post-session experience update (Algorithm 1, lines 26-29) ---------------
    def finish_session(self, rec_success, success_turn, max_turns):
        reward = self._session_reward(rec_success, success_turn, max_turns)
        if self.online_added >= self.session_cap or not self._context_text:
            return
        self.bank.add(self._context_text, self.acts, reward, bool(rec_success))
        self.online_added += 1

    def _session_reward(self, rec_success, success_turn, max_turns):
        """Critic (LLM) scores the finished trajectory; a deterministic outcome
        value is only the parse-failure fallback."""
        outcome = 'successful (a ground-truth item was accepted)' if rec_success \
            else 'unsuccessful (no ground-truth item accepted)'
        turns = success_turn if rec_success else max_turns
        prompt = SESSION_REWARD_PROMPT.format(
            domain=self.domain, trajectory=self._context_text,
            outcome=outcome, turns=turns, max_turns=max_turns)
        reward = self._num(self._dict(self.llm.ask_json(None, prompt)).get('reward'), -1.0)
        if 0.0 <= reward <= 1.0:
            return reward
        # fallback: outcome-based value
        if rec_success:
            return round(0.7 + 0.3 * (max_turns - success_turn) / max(max_turns, 1), 4)
        return 0.0

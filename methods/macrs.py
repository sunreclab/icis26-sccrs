"""MACRS (arXiv 2402.01135) reproduced on the iEvaLM protocol.

Ask / Recommend / Chit-chat responder agents + Planner + user-feedback-aware
reflection. Adaptations: BM25 catalog index instead of pgvector retrieval,
item attributes instead of e-commerce slots.
"""
from core.data import context_str, tokenize
from core import config
from methods.base import BaseMethod

DOMAIN_HINT = {
    'redial': 'genre, star (actor), director',
    'opendialkg': 'genre, actor, director, writer',
}


class MACRSState:
    def __init__(self):
        self.turn_id = 0
        self.user_profile = {}
        self.browsing_history = []
        self.act_history = []
        self.dialogue_history = []
        self.agent_suggestions = {}
        self.corrective_experiences = []
        self.last_system_response = None
        self.last_rec_failure_turn = None


class MACRS(BaseMethod):
    name = 'macrs'

    def __init__(self, bundle, llm, topk=10):
        super().__init__(bundle, llm)
        self.topk = topk
        self.state = MACRSState()
        self._cache_key = None
        self._response = ''
        self._rec_ids = []
        self.attrs = DOMAIN_HINT.get(bundle.kg_dataset, 'genre')

    def reset(self):
        self.state = MACRSState()
        self._cache_key = None
        self._response = ''
        self._rec_ids = []

    # -- iEvaLM API -----------------------------------------------------------
    def get_rec(self, conv_dict):
        labels = self.rec_labels(conv_dict)
        key = len(conv_dict['context'])
        if self._cache_key != key:
            self._process_turn(conv_dict)
            self._cache_key = key
        return [self._rec_ids], labels

    def get_conv(self, conv_dict):
        return self._response

    # -- dialogue context helpers --------------------------------------------
    @staticmethod
    def _last_user_text(conv_dict):
        ctx = conv_dict['context']
        for i in range(len(ctx) - 1, -1, -1):
            if i % 2 == 0 and ctx[i]:
                return ctx[i]
        return ''

    def _history_str(self, n=5):
        recent = self.state.dialogue_history[-n:]
        return '\n'.join(f"user: {d['user']}\nsystem({d.get('act','')}): {d['system']}"
                         for d in recent) or '(empty)'

    # -- one full MACRS turn --------------------------------------------------
    def _process_turn(self, conv_dict):
        st = self.state
        user_feedback = self._last_user_text(conv_dict)
        self._trace('TURN', f'macrs turn {st.turn_id + 1}: user feedback received',
                    user_feedback=user_feedback)

        if st.turn_id > 0:
            self._info_reflect(user_feedback)
            if st.act_history and st.act_history[-1] == 'recommend' \
                    and self._recommendation_failed(user_feedback):
                self._strategy_reflect(user_feedback)

        # parallel candidate generation
        rec_ids = self._retrieve(conv_dict, user_feedback)
        self._rec_ids = rec_ids
        ask_cand = self._ask_agent(user_feedback)
        rec_cand = self._recommend_agent(user_feedback, rec_ids)
        chat_cand = self._chitchat_agent(user_feedback)

        act, response = self._planner(ask_cand, rec_cand, chat_cand, rec_ids)
        self._trace('PLANNER-OUT', f'selected act "{act}" -> sent to user',
                    response=response)

        # state update
        st.act_history.append(act)
        st.dialogue_history.append({'user': user_feedback, 'system': response, 'act': act})
        st.last_system_response = response
        st.turn_id += 1
        self._response = response

    # -- retrieval (external recommender) -------------------------------------
    def _retrieve(self, conv_dict, user_feedback):
        st = self.state
        query_parts = [user_feedback] + [str(v) for v in st.user_profile.values()]
        query = ' '.join(p for p in query_parts if p)
        if not query.strip():
            query = context_str(conv_dict)
        ids = self.bundle.retrieve(query, k=self.topk)
        self._trace('RETRIEVER', f'BM25 index -> top-{len(ids)} ranking',
                    query=query[:120],
                    titles=[self.bundle.id2entity[i] for i in ids[:5]])
        return ids

    # -- reflection -----------------------------------------------------------
    def _info_reflect(self, user_feedback):
        st = self.state
        prompt = (
            "Infer the user's item preferences from the conversation. Only use what the "
            "user explicitly stated or confirmed; do NOT invent preferences from the "
            f"assistant's own suggestions.\nAttributes to consider: {self.attrs}.\n"
            f"Past preferences: {st.user_profile}\n"
            f"Browsing history: {st.browsing_history}\n"
            f"Dialogue history:\n{self._history_str()}\n"
            f"Latest user feedback: {user_feedback}\n"
            'Return JSON: {"current_demand": {attr: value, ...}, '
            '"browsing_history": [items or attributes mentioned]}'
        )
        out = self.llm.ask_json(None, prompt,
                                max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        if isinstance(out, dict):
            demand = out.get('current_demand') or {}
            if isinstance(demand, dict):
                for k, v in demand.items():
                    if v:
                        st.user_profile[str(k)] = str(v)
            hist = out.get('browsing_history') or []
            if isinstance(hist, list):
                seen = set(st.browsing_history)
                for item in hist:
                    item = str(item)
                    if item and item not in seen:
                        st.browsing_history.append(item)
                        seen.add(item)
        self._trace('REFLECTION(info)', 'user feedback -> Information Reflection '
                    '-> preference profile updated',
                    profile=dict(st.user_profile))

    def _recommendation_failed(self, user_feedback):
        # the recommender only ever sees the RAW seeker completion (official
        # writeback semantics: the simulator's "Sorry, " refusal prefix is
        # added only inside the seeker's own prompt), so failure must be
        # detected from explicit refusal markers rather than the prefix
        text = (user_feedback or '').strip().lower()
        refusal_markers = ('sorry', 'not interested', "don't like", 'do not like',
                           'not what i', 'not really', 'none of those',
                           'none of them', 'not looking for', "doesn't sound",
                           'does not sound', "isn't what", 'is not what',
                           'not a fan', 'no,')
        return any(marker in text for marker in refusal_markers)

    def _strategy_reflect(self, user_feedback):
        st = self.state
        prompt = (
            "The last recommendation was rejected. Based on the action trajectory, "
            "explain why it failed, then give short strategy suggestions for the "
            "Asking, Recommending and Chit-chatting agents, and summarize corrective "
            f"experiences for the Planner.\nTrajectory:\n{self._history_str(10)}\n"
            f"User feedback: {user_feedback}\n"
            'Return JSON: {"suggestions": {"ask": [...], "recommend": [...], '
            '"chitchat": [...]}, "corrective_experiences": [...]}'
        )
        out = self.llm.ask_json(None, prompt,
                                max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        if isinstance(out, dict):
            sugg = out.get('suggestions') or {}
            if isinstance(sugg, dict):
                st.agent_suggestions = {
                    k: [str(x) for x in (sugg.get(k) or [])][:5]
                    for k in ('ask', 'recommend', 'chitchat')
                }
            exps = out.get('corrective_experiences') or []
            if isinstance(exps, list):
                st.corrective_experiences = (
                    st.corrective_experiences + [str(e) for e in exps])[-20:]
            st.last_rec_failure_turn = st.turn_id
        self._trace('REFLECTION(strategy)', 'recommendation rejected -> Strategy '
                    'Reflection -> suggestions sent to all 3 agents + corrective '
                    'experiences sent to Planner',
                    suggestions=st.agent_suggestions)

    # -- responder agents -----------------------------------------------------
    def _ask_agent(self, user_feedback):
        prompt = (
            "You are the Asking Agent. Elicit missing preferences with ONE concise "
            f"question. Attributes available: {self.attrs}. Do NOT recommend items and "
            "do not repeat questions already asked.\n"
            f"Dialogue history:\n{self._history_str()}\n"
            f"Known preferences: {self.state.user_profile}\n"
            f"Suggestions: {self.state.agent_suggestions.get('ask', [])}\n"
            f"User message: {user_feedback}\n"
            'Return JSON: {"response": "<the question to ask>"}'
        )
        out = self.llm.ask_json(None, prompt,
                                max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        if isinstance(out, dict) and out.get('response'):
            ask = out['response'].strip()
        else:
            # rule-based fallback (official ask.py style)
            missing = [a for a in self.attrs.split(', ')
                       if not any(a.split()[0] in str(k).lower() for k in self.state.user_profile)]
            attr = missing[0] if missing else 'item'
            ask = f'Which {attr} do you like?'
        self._trace('AGENT(ask)', 'Asking Agent -> candidate question -> Planner',
                    candidate=ask)
        return ask

    def _recommend_agent(self, user_feedback, rec_ids):
        if not rec_ids:
            return None
        titles = [self.bundle.id2entity[i] for i in rec_ids if i in self.bundle.id2entity]
        listing = '\n'.join(f'{n}. {t}' for n, t in enumerate(titles, 1))
        prompt = (
            "You are the Recommending Agent. Using ONLY the externally ranked items "
            "below (do not invent or reorder them), write a short helpful response "
            f"presenting these {self.bundle.domain_word}s.\n"
            f"Dialogue history:\n{self._history_str()}\n"
            f"Known preferences: {self.state.user_profile}\n"
            f"Suggestions: {self.state.agent_suggestions.get('recommend', [])}\n"
            f"Ranked items:\n{listing}\n"
            'Return JSON: {"response": "<the recommendation text>"}'
        )
        out = self.llm.ask_json(None, prompt,
                                max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        rec = None
        if isinstance(out, dict) and out.get('response'):
            rec = out['response'].strip()
        else:
            rec = 'Here are a few options you might like:\n' + listing
        self._trace('AGENT(recommend)', 'Recommending Agent (input: ranked items '
                    'from Retriever) -> candidate text -> Planner', candidate=rec)
        return rec

    def _chitchat_agent(self, user_feedback):
        prompt = (
            "You are the Chit-chat Agent. Keep the conversation light and engaging to "
            f"elicit soft preference signals about {self.bundle.domain_word}s. Do NOT "
            "recommend or list items, and do not ask direct preference questions.\n"
            f"Dialogue history:\n{self._history_str()}\n"
            f"Suggestions: {self.state.agent_suggestions.get('chitchat', [])}\n"
            f"User message: {user_feedback}\n"
            'Return JSON: {"response": "<a friendly one-liner>"}'
        )
        out = self.llm.ask_json(None, prompt,
                                max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        chat = None
        if isinstance(out, dict) and out.get('response'):
            chat = out['response'].strip()
        else:
            chat = ('Happy to help! Tell me a bit more about what you like and I can '
                    'narrow it down.')
        self._trace('AGENT(chitchat)', 'Chit-chat Agent -> candidate one-liner -> Planner',
                    candidate=chat)
        return chat

    # -- planner --------------------------------------------------------------
    def _has_sufficient_preferences(self):
        profile = self.state.user_profile
        if not profile:
            return False
        return len(profile) >= 2

    def _planner(self, ask_cand, rec_cand, chat_cand, rec_ids):
        st = self.state
        sufficient = self._has_sufficient_preferences()
        # on the final chance or with enough info, prefer recommending
        candidates = []
        if ask_cand:
            candidates.append(('ask', ask_cand))
        if rec_cand:
            candidates.append(('recommend', rec_cand))
        if chat_cand:
            candidates.append(('chitchat', chat_cand))
        if not candidates:
            return 'ask', f'Which {self.attrs.split(",")[0].strip()} do you like?'

        cand_desc = '\n'.join(f'[id={i}] act={a}: {r}' for i, (a, r) in enumerate(candidates))
        prompt = (
            "You are the Planner Agent. Select exactly ONE candidate response "
            "(ask / recommend / chitchat) that best advances the dialogue. Consider: "
            "avoid repeating the same act, preference sufficiency, and corrective "
            "experiences. If preferences are sufficient, prefer recommending.\n"
            f"Preference sufficiency: {sufficient}\n"
            f"Act history: {st.act_history}\n"
            f"Corrective experiences: {st.corrective_experiences[-5:]}\n"
            f"Candidates:\n{cand_desc}\n"
            'Return JSON: {"selected_id": <integer id>}'
        )
        out = self.llm.ask_json(None, prompt,
                                max_tokens=config.SCCRS_JSON_MAX_TOKENS)
        idx = None
        if isinstance(out, dict) and isinstance(out.get('selected_id'), int):
            if 0 <= out['selected_id'] < len(candidates):
                idx = out['selected_id']
        llm_chose = idx is not None
        if idx is None:
            # heuristic fallback: recommend when sufficient, else ask
            rec_idx = next((i for i, (a, _) in enumerate(candidates)
                            if a == 'recommend'), None)
            ask_idx = next((i for i, (a, _) in enumerate(candidates)
                            if a == 'ask'), None)
            idx = rec_idx if (sufficient and rec_idx is not None) \
                else (ask_idx if ask_idx is not None else 0)
        act, response = candidates[idx]
        if sufficient and act != 'recommend':
            for a, r in candidates:
                if a == 'recommend':
                    act, response = a, r
                    break
        self._trace('PLANNER', f'{len(candidates)} candidates (ask/recommend/chitchat) '
                    '-> Planner LLM selection',
                    candidates=[a for a, _ in candidates],
                    chose=candidates[idx][0] if llm_chose else 'heuristic-fallback',
                    preference_sufficient=sufficient)
        return act, response

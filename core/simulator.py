"""LLM user simulator — faithful port of the iEvaLM free-form chat protocol.

The seeker persona is prompted with the ground-truth targets (official
template), replies are filtered sentence-by-sentence against target-title
leakage (rapidfuzz partial-ratio > 90) and prefixed with "Sorry, " while the
goal is unmet. The RAW completion is what the recommender sees and what gets
saved; the filtered+prefixed reply only re-enters the seeker's own prompt.

``ROLE_GUARD`` is a NON-official extension against role drift (ablation:
``use_role_guard=False``).
"""
import re

import nltk
from rapidfuzz import fuzz

from core import config

# official seeker instruction, verbatim from iEvaLM script/chat.py
OFFICIAL_SEEKER_TEMPLATE = (
    'You are a seeker chatting with a recommender for recommendation. '
    'Your target items: {}. You must follow the instructions below during chat.\n'
    'If the recommender recommend {}, you should accept.\n'
    'If the recommender recommend other items, you should refuse them and provide '
    'the information about {}. You should never directly tell the target item title.\n'
    'If the recommender asks for your preference, you should provide the information '
    'about {}. You should never directly tell the target item title.\n\n'
)

# NON-official extension: strict role/task rules against role drift of small
# simulator LLMs in long rejection loops. Kept separate for ablation.
ROLE_GUARD = (
    '\n=== SEEKER ROLE & STRATEGY (NON-OFFICIAL EXTENSION) ===\n'
    'You are the SEEKER (user). The other speaker is the RECOMMENDER.\n\n'
    'ROLE RULES:\n'
    '- Stay in the seeker role for the ENTIRE conversation, no matter how many turns pass.\n'
    '- Never recommend, suggest, introduce, or describe items TO the recommender.\n'
    '- Never write recommender-style sentences such as "I would recommend", '
    '"Based on your preferences", "You might like", "Let me suggest", or '
    '"Here are some options".\n'
    '- Never output content as if you are the recommender speaking.\n\n'
    'REFUSAL STRATEGY (when the recommender suggests non-target items):\n'
    '- Refuse politely, but VARY your wording every time. Do not repeat the '
    'same refusal phrase twice.\n'
    '- After 2 refusals, proactively share ONE specific preference attribute '
    '(genre, mood, actor, era, or plot style) that hints at what you want, '
    'WITHOUT naming the target item title.\n'
    '  Example: "Actually I\'m more in the mood for a quiet, tense thriller '
    'with a family-in-danger storyline." (without naming the target)\n'
    '- After sharing a preference, ask the recommender a follow-up question, '
    'e.g., "Do you have anything like that?"\n\n'
    'RESPONSE FORMAT:\n'
    '- Write 1 to 3 short, natural conversational sentences in the first person.\n'
    '- You are a casual person chatting with a friend, not a formal assistant.\n\n'
)

# per-turn reminder injected right before "Seeker:" (most effective position
# against role drift; disabled together with ROLE_GUARD)
SEEKER_ROLE_REMINDER = (
    '[Reminder: You are the SEEKER. Respond to the recommender in the first '
    'person as a casual consumer of recommendations. Do NOT speak as the '
    'recommender.]\n'
)

YEAR_PATTERN = re.compile(r'\(\d+\)')


class SeekerSimulator:
    """One simulated user pursuing the goal items of a test dialogue."""

    def __init__(self, llm, goal_items, use_role_guard=True):
        self.llm = llm
        self.use_role_guard = use_role_guard
        goal_item_list = [f'"{item}"' for item in goal_items]
        self.goal_item_str = ', '.join(goal_item_list)
        self.goal_item_list = goal_item_list
        self.goal_item_no_year_list = [
            YEAR_PATTERN.sub('', item).strip() for item in goal_item_list
        ]
        template = OFFICIAL_SEEKER_TEMPLATE + (ROLE_GUARD if use_role_guard else '')
        self.prompt = template.format(
            self.goal_item_str, self.goal_item_str,
            self.goal_item_str, self.goal_item_str)
        self.role_reminder = SEEKER_ROLE_REMINDER if use_role_guard else ''

    def add_context(self, context):
        """Seed the transcript with the original dialogue context."""
        for i, text in enumerate(context):
            if len(text) == 0:
                continue
            role_str = 'Seeker' if i % 2 == 0 else 'Recommender'
            self.prompt += f'{role_str}: {text}\n'

    def observe(self, recommender_text):
        self.prompt += f'Recommender: {recommender_text}\n'
        if self.role_reminder:
            self.prompt += self.role_reminder
        self.prompt += 'Seeker:'

    def respond(self, rec_success):
        """Generate the seeker reply and apply the official leakage filter.

        Returns ``(raw_text, prompt_reply)``: the raw completion is what gets
        written back to the dialogue; the filtered+prefixed reply only
        re-enters the seeker's own prompt.
        """
        seeker_text = self.llm.chat(
            [{'role': 'user', 'content': self.prompt}],
            temperature=0.0,
            max_tokens=config.SEEKER_MAX_TOKENS,
            stop=['Recommender', 'Recommender:', '\nSeeker'],
        ).strip()
        if not seeker_text:
            # role-drift silence (the stop list truncated the reply): retry
            # once without stop tokens, then use the deterministic fallback
            seeker_text = self.llm.chat(
                [{'role': 'user', 'content': self.prompt}],
                temperature=0.0,
                max_tokens=config.SEEKER_MAX_TOKENS,
            ).strip()
        if not seeker_text:
            seeker_text = config.SEEKER_SILENCE_FALLBACK

        seeker_response_no_movie_list = []
        for sent in nltk.sent_tokenize(seeker_text):
            use_sent = True
            for rec_item_str in self.goal_item_list + self.goal_item_no_year_list:
                if fuzz.partial_ratio(rec_item_str.lower(), sent.lower()) > 90:
                    use_sent = False
                    break
            if use_sent:
                seeker_response_no_movie_list.append(sent)
        seeker_response = ' '.join(seeker_response_no_movie_list).strip()
        if not seeker_response:
            seeker_response = "none of those are what I'm looking for."
        if not rec_success:
            seeker_response = 'Sorry, ' + seeker_response
        self.prompt += f' {seeker_response}\n'
        return seeker_text, seeker_response

"""Common interface for CRS methods evaluated under the iEvaLM protocol."""
from core.data import context_str


# official recommender instruction (iEvaLM script/chat.py)
RECOMMENDER_INSTRUCTION = (
    'You are a recommender chatting with the user to provide recommendation. '
    'You must follow the instructions below during chat.\n'
    'If you do not have enough information about user preference, you should ask '
    'the user for his preference.\n'
    'If you have enough information about user preference, you can give recommendation.'
)

# official instruction used by the LLM-based (ChatGPT) CRS in iEvaLM
CHAT_RECOMMENDER_INSTRUCTION = (
    'You are a recommender chatting with the user to provide recommendation. '
    'You must follow the instructions below during chat.\n'
    'If you do not have enough information about user preference, you should ask '
    'the user for his preference.\n'
    'If you have enough information about user preference, you can give recommendation. '
    'The recommendation list must contain 10 items that are consistent with user '
    'preference. The recommendation list can contain items that the dialog mentioned '
    "before. The format of the recommendation list is: no. title. Don't mention "
    'anything other than the title of items in your recommendation list.'
)


class BaseMethod:
    """A CRS plugged into the iEvaLM simulation loop.

    Mirrors the official ``RECOMMENDER`` wrapper API:
      * ``get_rec(conv_dict)  -> (ranked_entity_ids, label_entity_ids)``
      * ``get_conv(conv_dict) -> response_text``
    """

    name = 'base'

    def __init__(self, bundle, llm):
        self.bundle = bundle
        self.llm = llm
        # seed-context assistant turns (one turn = one system reply); set
        # per dialogue via seed_turns() before the simulation loop starts
        self.seed_turns_count = 0
        # verbose/test mode: when enabled, methods record their internal
        # routing and decisions (which agent produced what, what was passed
        # to whom) for inspection by interactive.py
        self.verbose = False
        self.trace = []

    def _trace(self, stage, detail, **data):
        """Record one internal-operation event (no-op unless verbose)."""
        if self.verbose:
            self.trace.append({'stage': stage, 'detail': detail, 'data': data})

    def set_llm(self, llm):
        """Swap the LLM client (used by the Ollama watchdog after it
        restarts the local server: the old client's connections are dead)."""
        self.llm = llm

    def seed_turns(self, n):
        """Number of assistant (system) turns already present in the seed
        context. Turn definition: one system reply = one turn, so these
        consume part of the session turn budget."""
        self.seed_turns_count = n

    # -- official-style helpers ---------------------------------------------
    def rec_labels(self, conv_dict):
        """Ground-truth target entity ids (official ChatGPT.get_rec behavior)."""
        return [self.bundle.entity2id[rec] for rec in conv_dict['rec']
                if rec in self.bundle.entity2id]

    def context_messages(self, conv_dict, system=CHAT_RECOMMENDER_INSTRUCTION):
        """Chat messages for the recommender side (official ChatGPT.get_conv)."""
        messages = [{'role': 'system', 'content': system}]
        for i, text in enumerate(conv_dict['context']):
            if len(text) == 0:
                continue
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({'role': role, 'content': text})
        return messages

    def chat_response(self, conv_dict):
        """Free-form recommender utterance, as the official ChatGPT CRS does."""
        return self.llm.chat(self.context_messages(conv_dict), temperature=0.0)

    # -- API to override ------------------------------------------------------
    def get_rec(self, conv_dict):
        raise NotImplementedError

    def get_conv(self, conv_dict):
        raise NotImplementedError

    def reset(self):
        """Called before each new dialogue (stateful methods override)."""

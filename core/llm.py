"""Unified LLM client (OpenAI-compatible chat API) for all components.

Backends: ``ollama`` (local, default) and ``deepseek`` (API). Includes a
retry-with-backoff wrapper and a JSON extraction helper.
"""
import json
import time

from openai import OpenAI

from core import config


class LLM:
    """Thin, retrying wrapper over an OpenAI-compatible chat endpoint."""

    def __init__(self, backend=None, model=None, api_key=None, base_url=None,
                 temperature=config.DEFAULT_TEMPERATURE, max_tokens=4096,
                 max_retries=5, timeout=config.LLM_TIMEOUT, think=None):
        self.backend = backend or config.DEFAULT_BACKEND
        cfg = config.BACKENDS[self.backend]
        self.model = model or cfg['model']
        self.api_key = api_key or cfg['api_key']
        self.base_url = base_url or cfg['base_url']
        if not self.api_key:
            raise ValueError(
                f"No API key for backend '{self.backend}'. Set the "
                f"environment variable or pass api_key explicitly.")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        # backend-specific extra request fields (ignored by non-ollama backends)
        self.extra_body = {}
        if cfg.get('reasoning_effort'):
            self.extra_body['reasoning_effort'] = cfg['reasoning_effort']
        if cfg.get('num_ctx'):
            self.extra_body['num_ctx'] = cfg['num_ctx']
        # reasoning on/off: the ollama qwen3.5 template ignores API-level
        # switches, so thinking OFF is done via the in-prompt '/no_think'
        # prefix; hidden reasoning tokens share the max_tokens budget
        if think is None:
            think = bool(cfg.get('think', False))
        self.think = think
        self.think_off_prefix = ''
        if self.backend == 'ollama':
            self.extra_body['chat_template_kwargs'] = {'enable_thinking': think}
            if not think:
                self.think_off_prefix = cfg.get('think_off_prefix', '')
        # keep the model resident between requests (avoids repeated reloads)
        if cfg.get('keep_alive'):
            self.extra_body['keep_alive'] = cfg['keep_alive']
        # per-request timeout so a wedged server cannot block forever
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url,
                              timeout=timeout)

    def chat(self, messages, temperature=None, max_tokens=None, stop=None,
             response_json=False):
        """Return the assistant's text for ``messages`` (retries with backoff)."""
        if self.think_off_prefix:
            messages = _inject_no_think(messages, self.think_off_prefix)
        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.max_tokens,
        )
        if stop:
            kwargs['stop'] = stop
        if self.extra_body:
            kwargs['extra_body'] = self.extra_body

        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ''
                if not text.strip():
                    print(f"[llm:{self.backend}:{self.model}] EMPTY completion "
                          f"(finish_reason={resp.choices[0].finish_reason})")
                return text.strip()
            except Exception as err:  # noqa: BLE001 - broad on purpose
                last_err = err
                msg = str(err).lower()
                # non-retryable: bad key / invalid request shape
                if 'api key' in msg or 'invalid api' in msg or '401' in msg:
                    raise
                if attempt == self.max_retries:
                    break
                # connection-style failures mean the server is probably down:
                # retry briefly, then fail so the watchdog can restart it
                is_conn = isinstance(err, (ConnectionError, TimeoutError)) \
                    or 'connection' in msg or 'connect' in msg or 'timed out' in msg
                wait = config.LLM_RETRY_CONN_WAIT if is_conn else min(60, 2 ** attempt)
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {self.max_retries} tries: {last_err}")

    def ask(self, system, user, **kw):
        msgs = []
        if system:
            msgs.append({'role': 'system', 'content': system})
        msgs.append({'role': 'user', 'content': user})
        return self.chat(msgs, **kw)

    def ask_json(self, system, user, **kw):
        """Ask and parse a JSON object out of the reply (robust to fences)."""
        raw = self.ask(system, user, **kw)
        return _extract_json(raw)


def _inject_no_think(messages, prefix):
    """Prepend the thinking-control directive to the LAST user message."""
    msgs = [dict(m) for m in messages]
    for m in reversed(msgs):
        if m.get('role') == 'user':
            content = m.get('content') or ''
            if not content.startswith(prefix.strip()):
                m['content'] = prefix + content
            break
    return msgs


def _extract_json(text):
    """Best-effort parse of the first JSON object/array in ``text``."""
    if text is None:
        return None
    text = text.strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:]
    for opener, closer in (('{', '}'), ('[', ']')):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == opener:
                depth += 1
            elif text[i] == closer:
                depth -= 1
                if depth == 0:
                    snippet = text[start:i + 1]
                    try:
                        return json.loads(snippet)
                    except json.JSONDecodeError:
                        break
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def make_llm(backend=None, model=None, **kw):
    return LLM(backend=backend, model=model, **kw)

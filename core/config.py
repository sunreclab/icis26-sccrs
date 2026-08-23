"""Global configuration: LLM backends and iEvaLM protocol defaults."""
import os

# dataset root, hosted inside the bundled iEvaLM-CRS-main checkout
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, 'iEvaLM-CRS-main', 'data')

BACKENDS = {
    'ollama': {
        'base_url': os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434/v1'),
        'model': os.getenv('OLLAMA_MODEL', 'qwen3.5:9b'),
        'api_key': os.getenv('OLLAMA_API_KEY', 'ollama'),
        # the in-prompt '/no_think' directive is the only reliable way to
        # disable reasoning on qwen3.5 (API-level switches are ignored)
        'think': os.getenv('OLLAMA_THINK', 'false').lower() in ('1', 'true', 'yes'),
        'think_off_prefix': os.getenv('OLLAMA_THINK_OFF_PREFIX', '/no_think '),
        # pin the context window; the server default silently truncates long dialogues
        'num_ctx': int(os.getenv('OLLAMA_NUM_CTX', '32768')),
        'keep_alive': os.getenv('OLLAMA_KEEP_ALIVE', '30m'),
    },
    'deepseek': {
        'base_url': os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'),
        'model': os.getenv('DEEPSEEK_MODEL', 'deepseek-v4-flash'),
        'api_key': os.getenv('DEEPSEEK_API_KEY', ''),
    },
}

DEFAULT_BACKEND = 'ollama'
DEFAULT_TEMPERATURE = 0.5

MAX_TURNS = 15
SEED = 42
# hidden reasoning tokens share the max_tokens budget, so these must be large
# enough for reasoning + visible reply on reasoning models
SEEKER_MAX_TOKENS = 32768
SCCRS_JSON_MAX_TOKENS = 32768
# unified presentation window: every method's ranking is capped at this top-K
# for success detection, saved rec_items and the fallback listing
REC_LIST_TOPK = 10
FUZZY_THRESHOLD = 90

# deterministic refusal used when the raw seeker completion stays empty
SEEKER_SILENCE_FALLBACK = "Sorry, none of those are what I'm looking for."
SEEKER_MAX_SILENT_TURNS = 3

LLM_TIMEOUT = 600               # per-request timeout (s)
LLM_RETRY_CONN_WAIT = 5         # seconds between retries on connection failures

OLLAMA_HEALTH_TIMEOUT = 5       # s for one health-check request
OLLAMA_RESTART_WAIT = 30        # s to poll the server after a restart
OLLAMA_RESTART_EVERY = 10       # periodic recycling: restart every N dialogs
OLLAMA_WARMUP_TIMEOUT = 900     # s for the post-restart model warm-up
OLLAMA_KEEP_ALIVE = '30m'
OLLAMA_MAX_CONSECUTIVE_FAILURES = 3

DATASETS = {
    'redial_eval': 'redial',
    'opendialkg_eval': 'opendialkg',
}

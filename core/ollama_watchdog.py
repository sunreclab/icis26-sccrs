"""Ollama watchdog: health check, restart and model warm-up.

Protects long simulation runs from a crashed/wedged local Ollama server:
``simulate.py`` asks the watchdog whether the server is alive after a failed
LLM call, and if not it kills/relaunches the server and warms the model back
into memory. Periodic recycling flushes Ollama's growing KV-cache memory.
"""
import json
import os
import subprocess
import time
import urllib.request

from core import config


class Watchdog:
    """Health-check + restart controller for the local Ollama server."""

    def __init__(self, base_url):
        # http://localhost:11434/v1 -> http://localhost:11434
        self.host = base_url.rsplit('/v1', 1)[0].rstrip('/')

    def healthy(self, timeout=None):
        """True when the local Ollama HTTP API answers."""
        timeout = timeout or config.OLLAMA_HEALTH_TIMEOUT
        try:
            req = urllib.request.Request(self.host + '/api/tags', method='GET')
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:  # noqa: BLE001 - any failure means "not healthy"
            return False

    def restart(self, model, warmup=True):
        """Kill and relaunch the local server, then warm the model up."""
        self._kill()
        time.sleep(2)
        self._launch()
        if not self._wait_healthy(config.OLLAMA_RESTART_WAIT):
            return False
        if warmup and model:
            self._warmup(model)
        return True

    @staticmethod
    def _kill():
        try:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/IM', 'ollama.exe'],
                               capture_output=True, timeout=15)
            else:
                subprocess.run(['pkill', '-f', 'ollama'],
                               capture_output=True, timeout=15)
        except Exception:  # noqa: BLE001 - server may already be dead
            pass

    @staticmethod
    def _launch():
        try:
            subprocess.Popen(['ollama', 'serve'],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001 - surfaced by the health poll
            pass

    def _wait_healthy(self, wait):
        deadline = time.time() + wait
        while time.time() < deadline:
            if self.healthy():
                return True
            time.sleep(1)
        return False

    def _warmup(self, model):
        """Load the model into memory with a tiny chat request."""
        body = json.dumps({
            'model': model,
            'messages': [{'role': 'user', 'content': 'ping'}],
            'stream': False,
            'keep_alive': config.OLLAMA_KEEP_ALIVE,
        }).encode('utf-8')
        try:
            req = urllib.request.Request(
                self.host + '/api/chat', data=body,
                headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(
                    req, timeout=config.OLLAMA_WARMUP_TIMEOUT) as resp:
                return resp.status == 200
        except Exception:  # noqa: BLE001 - non-fatal
            return False

"""Downloads that survive a slow or failed GitHub response.

A single read timeout used to make model v2 fail for a whole run (Dec 18, 2026), which silently put the
board on v1. Now each file is retried with a growing pause, and if every try fails but an older copy of the
file is already on disk (the Actions cache), that copy is used and a warning is logged.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

log = logging.getLogger("nbadash")


def fetch(url: str, dest: Path, force: bool, tries: int = 4, timeout: int = 120, pause: float = 10.0) -> None:
    if dest.exists() and not force:
        return
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return
        except Exception as e:  # network errors and HTTP errors alike
            last = e
            log.warning("download try %d/%d failed for %s: %s", k + 1, tries, dest.name, e)
            if k + 1 < tries:
                time.sleep(pause * (k + 1))
    if dest.exists():
        log.warning("using the cached copy of %s after %d failed downloads", dest.name, tries)
        return
    raise RuntimeError(f"could not download {dest.name}: {last}")

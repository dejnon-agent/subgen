#!/usr/bin/env python3
"""OPTIONAL word validity (any language NSSpellChecker has: fr, en, es, ...) from the macOS system spellchecker (NSSpellChecker via JXA/osascript),
no install. One osascript call per batch of unknown words; results cached in a JSON file.
Anywhere osascript is missing or fails (Linux, sandbox), or SUBGEN_NO_SPELLCHECK=1, check() returns {}
and callers fall back to the both-engines vocabulary (wordvote.validity: a word is valid when both
engines produced it). Future option: a Hunspell backend (hunspell fr_FR) behind the same check().
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

JXA = r"""
ObjC.import('AppKit');
function run(argv) {
  var sc = $.NSSpellChecker.sharedSpellChecker;
  if (!sc.setLanguage(argv[0])) { return 'NOLANG'; }
  sc.checkSpellingOfStringStartingAt('bonjour', 0);  // warm-up: the first call can time out
  var out = [];
  argv.slice(1).forEach(function (w) {
    var r = sc.checkSpellingOfStringStartingAt(w, 0);
    out.push(r.location > 1000000 ? '1' : '0');
  });
  return out.join('');
}
"""
BATCH = 400


def available():
    return bool(shutil.which("osascript")) and not os.environ.get("SUBGEN_NO_SPELLCHECK")


def check(words, cache_path=None, timeout=120, language="fr"):
    """{word: bool} for the given words (lowercase recommended)."""
    cache = {}
    cp = Path(cache_path) if cache_path else None
    if cp and cp.is_file():
        try:
            cache = json.loads(cp.read_text(encoding="utf-8"))
        except ValueError:
            cache = {}
    todo = sorted({w for w in words if w and w not in cache})
    if todo and available():
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            try:
                r = subprocess.run(["osascript", "-l", "JavaScript", "-e", JXA, language, *chunk],
                                   capture_output=True, text=True, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired):
                break
            flags = r.stdout.strip()
            if r.returncode != 0 or len(flags) != len(chunk):
                break
            cache.update({w: f == "1" for w, f in zip(chunk, flags)})
        if cp:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(cache, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return {w: cache[w] for w in words if w in cache}

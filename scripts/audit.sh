#!/bin/sh
# Fails (exit 1) when the tree contains material that must not ship: franchise/character names, personal paths,
# hostnames, IPs, e-mail addresses, subtitle fixtures. POSIX sh + grep only (works on a stock Mac).
#   scripts/audit.sh          audit the working tree (tracked + untracked, minus .gitignore'd)
cd "$(dirname "$0")/.." || exit 2
SELF="scripts/audit.sh"
fail=0

files() {
  if git rev-parse --git-dir >/dev/null 2>&1; then
    git ls-files --cached --others --exclude-standard
  else
    find . -type f -not -path './.git/*' | sed 's#^\./##'
  fi | grep -v "^$SELF\$"
}

scan() { # label, extended regex, [case-insensitive]
  label=$1; re=$2; flag=${3:--i}
  hits=$(files | while IFS= read -r f; do [ -f "$f" ] && grep -nIE $flag -- "$re" "$f" /dev/null; done)
  if [ -n "$hits" ]; then
    echo "✗ $label"; printf "%s\n" "$hits" | head -20 | sed 's/^/    /'; fail=1
  fi
}

scan "franchise / character names" 'smurf|schtroumpf|ast[eé]rix|ob[eé]lix|gargamel|azra[eë]l|idefix|idéfix|panoramix|abraracourcix|pokemon|pokémon|disney|marvel|simpsons'
scan "personal or infra names" 'metube|jellyfin|youtube|youtu\.be|brokebook|dejnon|stern-barbel|[a-z0-9-]+\.ts\.net'
scan "absolute home paths" '/Users/[A-Za-z]|/home/[a-z]'
scan "IP addresses" '(^|[^0-9.])(10|100|172|192)\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}([^0-9]|$)'
scan "legacy lexicon / gold files referenced" 'names_lexicon|gold_[a-z0-9_]*\.(txt|json)|\bep1[0-9][0-9]\b'

# e-mail addresses (placeholder noreply@example.invalid is allowed)
mails=$(files | while IFS= read -r f; do [ -f "$f" ] && grep -nIEo -- '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}' "$f" /dev/null; done | grep -v 'noreply@example\.invalid')
if [ -n "$mails" ]; then echo "✗ e-mail addresses"; printf "%s\n" "$mails" | head -20 | sed 's/^/    /'; fail=1; fi

# subtitle / transcript fixtures with real dialogue must never be committed
srt=$(files | grep -iE '\.(srt|vtt|ass|sub)$|\.fr\.|\.en\.|transcript' | grep -v '^docs/' )
if [ -n "$srt" ]; then echo "✗ subtitle/transcript-looking files (use synthetic text inside tests instead)"; echo "$srt" | sed 's/^/    /'; fail=1; fi

# runtime data and media never ship
data=$(files | grep -E '^(data|app/data|models|venv|\.venv)/|\.(mkv|mp4|m4a|wav|mp3|webm|mov)$')
if [ -n "$data" ]; then echo "✗ runtime data / media files"; echo "$data" | head | sed 's/^/    /'; fail=1; fi

# commit authors must be generic
if git rev-parse --git-dir >/dev/null 2>&1 && git rev-parse HEAD >/dev/null 2>&1; then
  bad=$(git log --format='%an <%ae>|%cn <%ce>' | tr '|' '\n' | sort -u | grep -v '^subgen <noreply@example\.invalid>$')
  if [ -n "$bad" ]; then echo "✗ non-generic commit authors"; echo "$bad" | sed 's/^/    /'; fail=1; fi
fi

[ "$fail" -eq 0 ] && echo "✓ audit clean"
exit $fail

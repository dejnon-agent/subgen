# Benchmarks

Measured on French only. English and Spanish run through the same pipeline and are **not benchmarked yet**.

Test material is described generically on purpose: a **French animated dub** (children's series), 10 to 22 minute
episodes. No transcripts or media are included in this repository.

## Method

Two independent engines transcribe the audio, then a word-level vote merges them:

| Engine | Strength |
|---|---|
| parakeet-ultra | accurate word timestamps, strong word accuracy |
| Whisper large-v3-turbo | good with names and rare words (takes your priming terms) |

Where the engines disagree, a ladder decides (first rule that fires wins): a tiebreak re-decode with Whisper
large-v3 and turbo over *only the disputed spans*, then known names, then spellchecker validity, then the side the
tiebreak is closer to, then turbo's words with parakeet's timings.

## Quality (10-minute clip, no engine favoured)

| Configuration | Meaning error % ↓ | WER % ↓ | Timing within 0.5 s ↑ | Turn splits ↑ | Priming names found | Hallucinated cues ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Word vote + tiebreak (subgen default)** | **16.1** | **22.3** | **78%** | **81%** | 27/28 | 4 |
| parakeet alone | 19.6 | 26.4 | 73% | 77% | 23/28 | 2 |
| a general speech-LLM transcriber | 20.7 | 27.9 | 54% | 55% | 22/28 | 23 |
| Whisper turbo alone | 21.0 | 27.6 | 51% | 74% | 23/28 | 6 |

Meaning error counts word differences that change the meaning; WER counts every difference. Lower is better for both.

## Human check

A blind vote over disputed spans of one episode (17 answers, ties count for each candidate): the default
configuration was picked 12 times and was the sole winner 6 times, ahead of the three alternatives tried
(8, 7 and 4 picks).

## Speed

20 episodes (258 minutes of audio) transcribed one at a time on an Apple Silicon Mac:

| | |
|---|---|
| Total wall time | 52.5 min |
| Mean real-time factor (wall ÷ audio) | 0.20 (about 5x faster than real time) |
| Cold run, 11.5 min episode | about 2 to 3 min (turbo 30 to 40 s, parakeet 16 to 35 s, tiebreak 80 to 180 s) |
| Cold run, 21 min episode | about 4 to 5.5 min |

"Cold" means no cache and includes model loading. The first and second passes are cached, so changing priming terms
and re-running the last pass takes seconds.

Caveats: one language, one kind of material, one machine class. Treat the numbers as indicative.

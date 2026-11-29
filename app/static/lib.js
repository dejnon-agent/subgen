// Browser helpers for the transcription UI (plain JS, no build step). The server-side twins live in app/lib.py.

export const splitTerms = (text) => text.split(/[\n,;]+/).map((term) => term.trim()).filter(Boolean);

// Where the draft pass ends on the progress bar (mirrors STAGE_SPAN["consensus_turbo"]["to"] in app/lib.py).
const DRAFT_AT_PERCENT = 50;

export function describeMilestone(run, pass) {
  const id = `${run}:${pass ?? 0}`;
  if (run > 0)
    return { id, kind: "rerun", label: pass === 1 ? `↻ #${run} draft` : `↻ #${run}`, atPercent: null };
  if (pass === 1)
    return { id, kind: "draft", label: "Draft", atPercent: DRAFT_AT_PERCENT };
  return { id, kind: "final", label: "Final", atPercent: 100 };
}

const words = (text) => text.split(/\s+/).filter(Boolean);
const hasLetters = (word) => /[\p{L}\p{N}]/u.test(word);
const normWord = (word) => word.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "") || word;
function lcsMatched(a, b) {
  const width = b.length + 1;
  const table = new Uint16Array((a.length + 1) * width);
  for (let i = 1;i <= a.length; i++) {
    for (let j = 1;j <= b.length; j++) {
      table[i * width + j] = a[i - 1] === b[j - 1] ? table[(i - 1) * width + j - 1] + 1 : Math.max(table[(i - 1) * width + j], table[i * width + j - 1]);
    }
  }
  const matched = new Array(b.length).fill(false);
  for (let i = a.length, j = b.length;i > 0 && j > 0; ) {
    if (a[i - 1] === b[j - 1]) {
      matched[j - 1] = true;
      i--;
      j--;
    } else if (table[(i - 1) * width + j] >= table[i * width + j - 1])
      i--;
    else
      j--;
  }
  return matched;
}
export function diffCues(prev, next) {
  return next.map((cue) => {
    const now = words(cue.text);
    const before = prev.filter((old) => Math.min(old.end, cue.end) - Math.max(old.start, cue.start) > 0.05).flatMap((old) => words(old.text)).map(normWord);
    const matched = lcsMatched(before, now.map(normWord));
    return now.map((text, i) => ({ text, changed: !matched[i] && hasLetters(text) }));
  });
}
export const countChanged = (diff) => diff.reduce((sum, tokens) => sum + tokens.filter((t) => t.changed).length, 0);
export function clock(sec) {
  const s = Math.floor(sec);
  return [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map((n) => String(n).padStart(2, "0")).join(":");
}
const stamp = (sec, separator) => {
  const ms = Math.round(sec * 1000);
  return `${clock(ms / 1000)}${separator}${String(ms % 1000).padStart(3, "0")}`;
};
export function toVtt(cues) {
  const body = cues.map((cue) => `${stamp(cue.start, ".")} --> ${stamp(cue.end, ".")}
${cue.text}`);
  return `WEBVTT

${body.join(`

`)}
`;
}
export function toSrt(cues) {
  const body = cues.map((cue, i) => `${i + 1}
${stamp(cue.start, ",")} --> ${stamp(cue.end, ",")}
${cue.text}`);
  return `${body.join(`

`)}
`;
}

export const GUIDE_STEPS = [
  { n: 1, label: "Link" },
  { n: 2, label: "Transcribe" },
  { n: 3, label: "Prime" },
  { n: 4, label: "Review" }
];
export function guide(c) {
  const viewable = c.hasDraft ? [3, 4] : c.hasMedia ? [4] : [];
  switch (c.status) {
    case null:
      if (!c.hasUrl) {
        return { current: 1, done: [], available: [], hint: "Paste a link to a single video (any site yt-dlp supports), or upload a file. Fetch previews a link first." };
      }
      return {
        current: 2,
        done: [1],
        available: [3],
        hint: c.hasPrime ? "Press Transcribe: the terms from step 3 are used in the last pass." : "Press Transcribe. Add names and rare words later in step 3, once you see what the transcript gets wrong."
      };
    case "probing":
    case "downloading":
      if (c.fetchOnly) {
        return { current: 1, done: [], available: [], hint: "Fetching: checking the link and downloading the video…" };
      }
      return {
        current: 2,
        done: [1],
        available: viewable,
        hint: c.status === "probing" ? "Checking the link…" : "Downloading the video…"
      };
    case "ready":
      return {
        current: 2,
        done: [1],
        available: [3, 4],
        hint: "Fetched: check the details and play the video in step 4. Then press Transcribe."
      };
    case "transcribing":
      return {
        current: 2,
        done: [1],
        available: viewable,
        hint: c.hasDraft ? "The draft is ready: play the video and compare while passes 2–3 refine it." : "Transcribing. The draft appears after pass 1."
      };
    case "failed":
      if (c.fetchOnly) {
        return { current: 1, done: [], available: [], hint: "Fetching failed. Check the link (see the message above) and try again." };
      }
      return {
        current: 2,
        done: [1],
        available: c.canRetranscribe ? [3] : [],
        hint: c.canRetranscribe ? "That run failed. Fix the cause (see the message above), then press Transcribe again, or ↻ Retry in step 3." : "That run failed. Fix the link (see the message above) and press Transcribe again."
      };
    case "done":
      return {
        current: 4,
        done: [1, 2],
        available: c.canRetranscribe ? [3] : [],
        hint: c.reviewed ? "Wrong names? Update the terms in step 3, then redo step 6 (only the last pass reruns) or redo all steps. Happy? Download here." : "Review: play the video and click the milestones on the bar to see what each pass changed (yellow)."
      };
  }
}

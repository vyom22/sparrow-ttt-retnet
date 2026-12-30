"""Measure your own AI coding bill from Claude Code's local session logs.

    python3 measure_sessions.py                  # reads ~/.claude/projects
    python3 measure_sessions.py path/to/folder   # or any folder of .jsonl logs

It prints numbers only, never what your sessions said: model calls, tokens read
(new and cached), tokens written (thinking included), lines written to code
files, tokens per 2,000 lines, and that workload priced as GPU rent on open
models with the formulas in kv_cache_math.py (keep both files in one folder).

How it counts
- One API call per message id. Logs repeat a message once per content block,
  and forked or resumed sessions copy earlier messages, so repeats are dropped.
- Tokens read = input + cache writes + cache reads. Written = output tokens,
  which include thinking.
- Lines of code = lines in Write contents and Edit new_strings, in files with a
  code or markup extension (.py, .js, .ts, .html, .css, .swift, ...). Edits count
  every line typed, unchanged context lines too, so this flatters the agent.
- Sub-agent logs are included: their tokens are part of the job.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import kv_cache_math as k

CODE_EXT = {
    ".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".swift",
    ".dart", ".kt", ".java", ".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm", ".metal", ".rs",
    ".go", ".rb", ".sql", ".r", ".jl", ".lua", ".cu", ".vue", ".svelte", ".php",
    ".html", ".htm", ".css", ".scss", ".sass", ".less", ".svg",
}
USAGE = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
CHARS_PER_TOKEN = 3.5         # rough, for code and prose; only used for the thinking estimate
PER = 2_000                   # lines of code


def code_lines(name, inp):
    """Lines of code an Edit/Write tool call typed, or 0 if it isn't a code file."""
    if Path(inp.get("file_path") or "").suffix.lower() not in CODE_EXT:
        return 0
    if name == "Write":
        texts = [inp.get("content")]
    elif name == "Edit":
        texts = [inp.get("new_string")]
    elif name == "MultiEdit":
        texts = [e.get("new_string") for e in inp.get("edits") or []]
    else:
        return 0
    return sum(len(t.splitlines()) for t in texts if isinstance(t, str))


def scan(root):
    calls = {}                                  # message id -> [session, input, cache write, cache read, output]
    lines = defaultdict(int)                    # session -> lines of code
    seen = set()
    visible = 0                                 # characters of visible text and tool input
    for path in sorted(Path(root).expanduser().rglob("*.jsonl")):
        with open(path, errors="ignore") as fh:
            for raw in fh:
                if '"assistant"' not in raw:
                    continue
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue
                m = d.get("message") if d.get("type") == "assistant" else None
                if not isinstance(m, dict) or m.get("model") == "<synthetic>":
                    continue
                mid = m.get("id") or d.get("uuid")
                sid = d.get("sessionId", "?")
                c = calls.setdefault(mid, [sid, 0, 0, 0, 0])
                u = m.get("usage") or {}
                for i, key in enumerate(USAGE, start=1):
                    c[i] = max(c[i], u.get(key) or 0)
                for b in m.get("content") or []:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        key = (mid, b.get("text"))
                        if key not in seen:
                            seen.add(key)
                            visible += len(b.get("text") or "")
                    elif b.get("type") == "tool_use" and b.get("id") not in seen:
                        seen.add(b.get("id"))
                        inp = b.get("input") or {}
                        visible += len(json.dumps(inp, ensure_ascii=False))
                        lines[c[0]] += code_lines(b.get("name"), inp)
    return calls, lines, visible


def summarise(calls, lines, visible):
    t = dict(calls=len(calls), sessions=len({c[0] for c in calls.values()}), lines=sum(lines.values()),
             new=0, cached=0, written=0, max_context=0, pairs_kept=0.0, pairs_reread=0.0)
    per_session = defaultdict(int)
    contexts = []
    for sid, inp, cw, cr, out in calls.values():
        new = inp + cw
        t["new"] += new
        t["cached"] += cr
        t["written"] += out
        contexts.append(cr + new)
        per_session[sid] += cr + new + out
        # (token, earlier token) pairs that attention compares
        t["pairs_kept"] += new * cr + new * new / 2 + out * (cr + new) + out * out / 2
        t["pairs_reread"] += (cr + new + out) ** 2 / 2
    t["max_context"] = max(contexts, default=0)
    t["median_context"] = statistics.median(contexts) if contexts else 0
    t["visible_share"] = min(1.0, visible / CHARS_PER_TOKEN / t["written"]) if t["written"] else 0
    big = [PER * per_session[s] / n for s, n in lines.items() if n >= 1_000]
    t["median_session_per_2k"] = statistics.median(big) if big else 0
    t["sessions_1k_lines"] = len(big)
    return t


def show(t):
    if not t["lines"]:
        print("No lines of code found in these logs.")
        return
    read = t["new"] + t["cached"]
    s = PER / t["lines"]
    print(f"{t['sessions']} sessions, {t['calls']:,} model calls, {t['lines']:,} lines of code written")
    print(f"tokens read {read / 1e9:.2f}B ({t['cached'] / read:.1%} from cache), written {t['written'] / 1e6:.1f}M"
          f" (~{1 - t['visible_share']:.0%} thinking, rough)")
    print(f"context per call: median {t['median_context']:,.0f} tokens, largest {t['max_context']:,}")
    print(f"\nPER {PER:,} LINES OF CODE (average over everything above)")
    print(f"   read {read * s / 1e6:.1f}M tokens ({t['cached'] * s / 1e6:.1f}M from cache), written {t['written'] * s / 1e3:.0f}K")
    print(f"   that's {read / t['written']:.0f} tokens read for every token written")
    if t["sessions_1k_lines"]:
        print(f"   median session ({t['sessions_1k_lines']} with 1,000+ lines): {t['median_session_per_2k'] / 1e6:.1f}M tokens")
    print(f"\nTHE SAME TOKENS AS GPU RENT (H100 at {k.UTILISATION:.0%} of peak, ${k.USD_PER_GPU_HOUR}/h, Rs {k.INR_PER_USD}/$)")
    for line in k.job_bill(t, PER / t["lines"]):
        print("   " + line)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "~/.claude/projects"
    show(summarise(*scan(root)))

"""
Render the charts in assets/ from the JSON files in results/.

    python scripts/make_charts.py

Static PNGs (light surface). Colours are a colour-blind-validated categorical palette
used in a fixed order; values are labelled directly so no chart relies on colour alone.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES, OUT = os.path.join(REPO, "results"), os.path.join(REPO, "assets")

SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow (fixed order)

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 12,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis == "y":
        ax.spines["left"].set_visible(False)
    else:
        ax.spines["bottom"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)


def end_dot(ax, x, y, color):
    ax.plot([x], [y], "o", ms=8, color=color, mec=SURFACE, mew=2, zorder=5, clip_on=False)


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8, color=INK2, ha="left", va="bottom")


def hbar(ax, y, value, height, color, px_round=4):
    """Horizontal bar as one path: square at the baseline, rounded data end.
    Call after the axis limits are final (corner radii are converted from pixels)."""
    if value <= 0:
        return
    ax.figure.canvas.draw()
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    ux, uy = abs(x1 - x0), abs(y1 - y0)  # pixels per data unit
    rx = min(px_round / ux, value / 2)
    ry = min(px_round / uy, height / 2)
    k = 0.5523  # cubic Bezier quarter-circle constant
    top, bot, end = y - height / 2, y + height / 2, value
    verts = [(0, top), (end - rx, top),
             (end - rx + k * rx, top), (end, top + ry - k * ry), (end, top + ry),
             (end, bot - ry),
             (end, bot - ry + k * ry), (end - rx + k * rx, bot), (end - rx, bot),
             (0, bot), (0, top)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
             Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, linewidth=0))


# ── 1. memory / latency vs context ───────────────────────────────────────────

def chart_memory_latency():
    d = load("memory_latency_cpu.json")
    rows = d["rows"]
    ctx = [r["context"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    panels = [("Memory held per conversation (MB)", "sparrow_state_mb", "kv_cache_mb",
               "{:,.1f} MB", "{:,.0f} MB"),
              ("Time per generated token (ms, CPU)", "sparrow_ms_per_token", "transformer_ms_per_token",
               "{:.0f} ms", "{:.0f} ms")]
    for ax, (title, s_key, t_key, s_fmt, t_fmt) in zip(axes, panels):
        style(ax)
        s = [r[s_key] for r in rows]
        t = [r[t_key] for r in rows]
        ax.plot(ctx, t, color=SERIES[1], lw=2, solid_capstyle="round")
        ax.plot(ctx, s, color=SERIES[0], lw=2, solid_capstyle="round")
        end_dot(ax, ctx[-1], t[-1], SERIES[1])
        end_dot(ax, ctx[-1], s[-1], SERIES[0])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ctx)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v) // 1024}k"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlim(ctx[0] / 1.25, ctx[-1] * 1.25)
        ax.set_ylim(0, max(t) * 1.18)
        ax.set_xlabel("Context length (tokens)")
        ax.set_title(title)
        ax.annotate("Transformer KV cache  " + t_fmt.format(t[-1]), (ctx[-1], t[-1]),
                    xytext=(-8, 10), textcoords="offset points", ha="right", fontsize=9, color=INK)
        ax.annotate("Sparrow  " + s_fmt.format(s[-1]), (ctx[-1], s[-1]),
                    xytext=(-8, 10), textcoords="offset points", ha="right", fontsize=9, color=INK)
    fig.suptitle("Constant memory and constant time per token, at any context length",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold", y=0.975)
    note(fig, "Sparrow 154M (released weights) vs the GPT-2-small transformer architecture "
              "(124M, plain multi-head KV cache), both fp32 on the same Apple M4 Pro CPU. "
              "MB = 2^20 bytes.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(os.path.join(OUT, "memory_latency.png"), dpi=200)
    plt.close(fig)


# ── 2. long-context loss ─────────────────────────────────────────────────────

def chart_long_context():
    d = load("long_context_wikitext103.json")
    v = d["variants"]
    b = v["raw"]["bucket_size"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    style(ax)
    series = [("raw", "As trained, one stream", SERIES[1]),
              ("windowed", "Reset every 1,024 tokens", SERIES[2]),
              ("stabilized", "With the stabiliser, one stream", SERIES[0])]
    for key, label, color in series:
        ys = v[key]["buckets"]
        xs = [(i + 0.5) * b for i in range(len(ys))]
        ax.plot(xs, ys, color=color, lw=2, solid_joinstyle="round", solid_capstyle="round",
                label=f"{label}: {v[key]['beyond_1024']:.2f}")
        end_dot(ax, xs[-1], ys[-1], color)
    ymin = 2.9
    ax.set_ylim(ymin, 10)
    ax.axvline(1024, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate("training context (1,024)", (1024, ymin), xytext=(6, 4), textcoords="offset points",
                fontsize=8.5, color=INK2, va="bottom")
    ax.set_xlim(0, d["tokens"] * 1.0)
    ax.set_xlabel("Position in the text (tokens)")
    ax.set_ylabel("Next-token loss (nats, mean per 256 tokens)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0), frameon=False, fontsize=9.5,
                    title="Mean loss after position 1,024 (lower is better)", title_fontsize=9,
                    alignment="left", handlelength=1.6)
    leg.get_title().set_color(INK2)
    ax.set_title("Reading 16,384 tokens of WikiText-103 in a single pass", pad=12)
    note(fig, "The stabiliser leaves the first 1,024 tokens untouched; after that it sets head-0 "
              "decay 1.0 -> 0.999 and relaxes the TTT fast weights toward W0 (W <- W0 + 0.999 (W - W0)).")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "long_context.png"), dpi=200)
    plt.close(fig)


# ── 3. tokenizer fertility ───────────────────────────────────────────────────

def chart_tokenizer():
    d = load("tokenizer_fertility_flores200.json")
    langs = [("eng_Latn", "English"), ("hin_Deva", "Hindi"), ("mar_Deva", "Marathi"),
             ("ben_Beng", "Bengali"), ("tam_Taml", "Tamil"), ("tel_Telu", "Telugu")]
    toks = [("Sparrow-64k", "Sparrow-64k (this repo)"), ("Sarvam-1", "Sarvam-1"),
            ("o200k_base", "GPT-4o (o200k)"), ("gpt2", "GPT-2")]
    fig, ax = plt.subplots(figsize=(10, 6.2))
    style(ax, grid_axis="x")
    h, gap = 0.18, 0.03
    ax.set_xlim(0, 27.5)
    ax.set_ylim(len(langs) - 0.45, -0.6)
    for gi, (lk, lname) in enumerate(langs):
        for si, (tk, _) in enumerate(toks):
            y = gi + (si - 1.5) * (h + gap)
            val = d[tk][lk]["fertility"]
            hbar(ax, y, val, h, SERIES[si])
            ax.text(val + 0.25, y, f"{val:.1f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels([n for _, n in langs], fontsize=10, color=INK)
    ax.set_xlabel("Tokens per word (lower = shorter sequences, cheaper training and inference)")
    handles = [Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(len(toks))]
    ax.legend(handles, [n for _, n in toks], loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Same 1,012 sentences in six languages (FLORES-200 devtest)")
    note(fig, "The released 154M model uses the GPT-2 tokenizer; Sparrow-64k is a separate release "
              "trained for Indic and medical text.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, "tokenizer_fertility.png"), dpi=200)
    plt.close(fig)


# ── 4. TTT ablation ──────────────────────────────────────────────────────────

def chart_ttt_ablation():
    d = load("ttt_ablation_wikitext103.json")["loss"]
    base = d["baseline (all TTT on)"]
    layers = [(int(k.split()[1]), v - base) for k, v in d.items() if k.startswith("layer ")]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    style(ax, grid_axis="x")
    ax.set_xlim(0, 4.8)
    ax.set_ylim(11.6, -0.6)
    for layer, delta in layers:
        hbar(ax, layer, max(delta, 0.0), 0.55, SERIES[0])
        txt = (f"+{delta:.2f}" if delta >= 0.01 else
               "\u2248 0" if abs(delta) < 0.0005 else f"{delta:+.3f}")
        ax.text(max(delta, 0) + 0.06, layer, txt, va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(12))
    ax.set_yticklabels([f"Layer {i}" for i in range(12)], color=INK)
    ax.set_xlabel("Increase in loss when that layer's test-time update is switched off (nats)")
    ax.set_title("Only 2 of the 12 TTT layers learned to use their fast weights")
    note(fig, f"WikiText-103 test, 32,768 tokens; baseline loss {base:.3f}. Switching off = setting the "
              "layer's inner learning rate eta to 0.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, "ttt_ablation.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn in (chart_memory_latency, chart_long_context, chart_tokenizer, chart_ttt_ablation):
        try:
            fn()
            print("wrote", fn.__name__)
        except (FileNotFoundError, KeyError) as e:
            print("skipped", fn.__name__, "-", e)

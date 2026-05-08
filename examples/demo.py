"""Demo: run a synthetic 14-turn agent trace twice, once with no folding
and once with context-fold, then plot cumulative input tokens per turn.

The cumulative input tokens at turn N is the total tokens an LLM would have
to read at turn N when the entire conversation up to turn N is sent in the
prompt. This is the standard cost driver for stateless chat completion APIs.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from context_fold import ContextFolder, default_tokenizer
from sample_trace import build_trace


def cumulative_tokens_baseline(trace, tokenizer):
    """No folding. Every turn appends its raw blocks. Cumulative tokens at
    turn N is the running sum of all tokens up to and including turn N."""
    cumulative = []
    total = 0
    for turn in trace:
        for block in turn:
            total += tokenizer.count(block)
        cumulative.append(total)
    return cumulative


def cumulative_tokens_folded(trace, tokenizer):
    """With folding. Each turn's blocks are folded against the running
    registry before being added. The cumulative count is the running sum
    of folded-block tokens up to and including each turn."""
    folder = ContextFolder(min_tokens=20, tokenizer=tokenizer)
    cumulative = []
    total = 0
    for turn in trace:
        folded, _ = folder.fold(turn)
        for block in folded:
            total += tokenizer.count(block)
        cumulative.append(total)
    return cumulative


def render_chart(turns, baseline, folded, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(1, len(turns) + 1))

    fig, (ax_line, ax_bar) = plt.subplots(
        nrows=1, ncols=2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.4, 1]}
    )

    ax_line.plot(x, baseline, marker="o", linewidth=2.2, label="without context-fold", color="#c0392b")
    ax_line.plot(x, folded, marker="s", linewidth=2.2, label="with context-fold", color="#2980b9")
    ax_line.fill_between(x, folded, baseline, color="#c0392b", alpha=0.10)
    ax_line.set_xlabel("Turn")
    ax_line.set_ylabel("Cumulative input tokens")
    ax_line.set_title("Input tokens per turn over a 14-turn agent run")
    ax_line.set_xticks(x)
    ax_line.grid(True, linestyle="--", alpha=0.35)
    ax_line.legend(loc="upper left")

    final_baseline = baseline[-1]
    final_folded = folded[-1]
    saved = final_baseline - final_folded
    pct = 100.0 * saved / final_baseline if final_baseline else 0.0

    bars = ax_bar.bar(
        ["baseline", "context-fold"],
        [final_baseline, final_folded],
        color=["#c0392b", "#2980b9"],
        width=0.55,
    )
    ax_bar.set_ylabel("Total input tokens at final turn")
    ax_bar.set_title(f"Final-turn total. Saved {saved} tokens, {pct:.1f} percent")
    for bar, value in zip(bars, [final_baseline, final_folded]):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax_bar.set_ylim(0, max(final_baseline, final_folded) * 1.18)
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("context-fold: token reduction on a repetitive agent trace", fontsize=13, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tokenizer = default_tokenizer()
    trace = build_trace()

    baseline = cumulative_tokens_baseline(trace, tokenizer)
    folded = cumulative_tokens_folded(trace, tokenizer)

    print(f"tokenizer: {tokenizer.name}")
    print(f"turns: {len(trace)}")
    print()
    print("turn | baseline | folded | saved | saved_pct")
    print("-" * 50)
    for i, (b, f) in enumerate(zip(baseline, folded), start=1):
        saved = b - f
        pct = 100.0 * saved / b if b else 0.0
        print(f"{i:>4} | {b:>8} | {f:>6} | {saved:>5} | {pct:>7.1f}%")
    print()

    final_b, final_f = baseline[-1], folded[-1]
    saved = final_b - final_f
    pct = 100.0 * saved / final_b if final_b else 0.0
    print(f"Final-turn baseline tokens: {final_b}")
    print(f"Final-turn folded tokens:   {final_f}")
    print(f"Saved:                      {saved} ({pct:.1f}%)")

    out_path = ROOT / "docs" / "before_after.png"
    render_chart(trace, baseline, folded, out_path)
    print(f"\nChart written to: {out_path}")

    # Emit machine-readable line for the build script to scrape.
    print(f"\nMETRIC=cumulative_input_tokens_at_turn_14 BASELINE={final_b} RESULT={final_f}")


if __name__ == "__main__":
    main()

"""Draws docs/images/accuracy.svg from reports/evaluation.json. Run by `make train`."""

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parent
SERIF = "Georgia, 'Times New Roman', serif"
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SFMono-Regular', Consolas, monospace"
INK, MUTED, PAPER, LINE = "#1d1b18", "#59534a", "#f7f3eb", "#d9d1c3"
MODEL, BASELINE = "#2a8a6a", "#a9a196"
ROWS = [
    ("holdout", "Homes held out of training", "same areas, full location"),
    ("holdout_zip_only", "Only the ZIP code known", "what the web page usually has"),
    ("zip_held_out", "ZIP codes never seen", "a new area"),
    ("later_sales", "Later sales", "trained before March 2015"),
    ("baseline_zip_median_rate", "Baseline", "ZIP median price per sq ft"),
]
LEFT, WIDEST = 330, 480


def text(x, y, content, size, fill=INK, font=SANS, weight=400):
    return (
        f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" '
        f'fill="{fill}" font-weight="{weight}">{content}</text>'
    )


def chart(results):
    errors = [results[key]["median_ape"] for key, _, _ in ROWS]
    summary = "; ".join(f"{row[1]}: {e:.1%}" for row, e in zip(ROWS, errors, strict=True))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 392" role="img" '
        'aria-labelledby="t d"><title id="t">Typical estimate error by test</title>'
        f'<desc id="d">{summary}</desc>',
        f'<rect x=".5" y=".5" width="919" height="391" rx="18" fill="{PAPER}" stroke="{LINE}"/>',
        text(36, 50, "How far off is a typical estimate?", 24, font=SERIF),
        text(36, 74, "Median error, as a share of the sale price. Lower is better.", 14, MUTED),
    ]
    for i, ((key, name, note), error) in enumerate(zip(ROWS, errors, strict=True)):
        y = 104 + i * 54
        width = WIDEST * error / max(errors)
        fill = BASELINE if key.startswith("baseline") else MODEL
        parts += [
            text(36, y + 16, name, 15, weight=600),
            text(36, y + 34, note, 12.5, MUTED),
            f'<path d="M{LEFT} {y + 4}h{width - 4:.1f}a4 4 0 0 1 4 4v18a4 4 0 0 1 -4 4'
            f'h-{width - 4:.1f}z" fill="{fill}"/>',
            text(round(LEFT + width + 12, 1), y + 24, f"{error:.1%}", 18, font=MONO, weight=600),
        ]
    parts.append(f'<path d="M{LEFT} 98V364" stroke="{INK}" stroke-opacity=".35"/></svg>\n')
    return "".join(parts)


if __name__ == "__main__":
    results = json.loads((DOCS.parent / "reports" / "evaluation.json").read_text("utf-8"))
    out = DOCS / "images" / "accuracy.svg"
    out.write_text(chart(results), encoding="utf-8", newline="\n")

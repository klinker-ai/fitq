"""Palette for the generated figures, scoped to the figure so it works inline or as an image.

Light values hold 4.5:1 (text) and 3:1 (marks, bars) on white; dark values the
same on a near-black canvas. The background stays transparent: the embedding
page supplies the canvas."""

STYLE = """<style>
.fq-figure {
    --ink: #17181a;
    --muted: #6b6b6b;
    --accent: #2f8f8f;
    --green: #3e8e41;
    --partial: #5f8787;
    --bad: #c95050;
    --warn: #c46a6a;
}
@media (prefers-color-scheme: dark) {
    .fq-figure {
        --ink: #e6e6e6;
        --muted: #a8a8a8;
        --accent: #7fd1d1;
        --green: #7fd17f;
        --partial: #afd0d0;
        --bad: #ef7f7f;
        --warn: #e7a0a0;
    }
}
.fq-ink { fill: var(--ink); }
.fq-muted { fill: var(--muted); }
.fq-accent { fill: var(--accent); }
.fq-green { fill: var(--green); }
.fq-partial { fill: var(--partial); }
.fq-bad { fill: var(--bad); }
.fq-warn { fill: var(--warn); }
.fq-grid { stroke: var(--muted); stroke-opacity: 0.35; }
</style>"""

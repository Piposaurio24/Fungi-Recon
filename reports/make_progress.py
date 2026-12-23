"""Progress report for the Chile Fungi ID project, rebuilt from the data and every run.

Reads reports/progress_log.json (dated notes), data/processed/*.csv and runs/*/metrics.json,
and writes reports/progress.pdf. Run it again after every step.

Usage: python reports/make_progress.py
"""
import json
import tempfile
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "progress.pdf"
TMP = Path(tempfile.mkdtemp())
BLUE, ORANGE, RED, INK, MUTED, GRID = "#257de0", "#f47230", "#c62828", "#191919", "#666666", "#e6e6e6"

# Runs in the order they are reported; a run appears once its metrics.json exists.
RUNS = [
    ("bioclip_zeroshot", "BioCLIP zero-shot (no training)", "whole photo"),
    ("bioclip_probe", "BioCLIP + linear probe", "whole photo"),
    ("bioclip_zeroshot_crop", "BioCLIP zero-shot (no training)", "cropped"),
    ("bioclip_probe_crop", "BioCLIP + linear probe", "cropped"),
    ("bioclip_ft", "BioCLIP fine-tuned end to end", "whole photo"),
    ("bioclip_ft_crop", "BioCLIP fine-tuned end to end", "cropped"),
    ("bioclip_ft_morel", "Fine-tuned + morels (57 sp.)", "whole photo"),
]

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})

styles = getSampleStyleSheet()
body = ParagraphStyle("b", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=MUTED)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4)
h3 = ParagraphStyle("h3", parent=body, fontName="Helvetica-Bold", fontSize=10, leading=13, spaceBefore=6, spaceAfter=1)


def pct(x):
    return f"{100 * x:.1f}%"


head = ParagraphStyle("head", parent=body, fontName="Helvetica-Bold", fontSize=8, leading=9.5, textColor=MUTED)
head_r = ParagraphStyle("head_r", parent=head, alignment=2)


def table(rows, widths, bold_last=False, align_right_from=1, align_right_to=-1):
    last = len(rows[0]) + align_right_to if align_right_to < 0 else align_right_to
    rows = [[Paragraph(str(h), head_r if align_right_from <= i <= last else head) for i, h in enumerate(rows[0])]] + rows[1:]
    t = Table(rows, colWidths=widths, repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(MUTED)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
        ("ALIGN", (align_right_from, 0), (align_right_to, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, 0), "BOTTOM"),
        ("VALIGN", (0, 1), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if bold_last:
        style.append(("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 8.5))
    t.setStyle(TableStyle(style))
    return t


def clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


story = []
story.append(Paragraph("Chile Fungi ID: progress report", h1))
story.append(Paragraph(f"Updated {date.today():%d %B %Y}. Rebuilt from the data and every run with "
                       "<font face='Courier'>python reports/make_progress.py</font>.", small))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "Goal: a web page that names Chilean fungi from a photo, in the spirit of the Chile Bird ID app: "
    "same pipeline (iNaturalist photos, an observation-level split, BioCLIP, a place-and-season prior, "
    "models running in the browser), adapted to fungi. Because a wrong answer about a mushroom can kill, "
    "the app will never say that a species is edible, and it warns about toxic and deadly species.", body))

# --- Results (first, once there are any) ----------------------------------------------------------
done = [(k, m, i, json.loads((REPO / "runs" / k / "metrics.json").read_text())) for k, m, i in RUNS
        if (REPO / "runs" / k / "metrics.json").exists()]
species = pd.read_csv(REPO / "data/processed/species.csv")
info = pd.read_csv(REPO / "data/processed/species_info.csv", keep_default_na=False)
splits = pd.read_csv(REPO / "data/processed/splits.csv")
test = splits[splits.split == "test"]

story.append(Paragraph("Results so far", h2))
if not done:
    story.append(Paragraph("No model has been evaluated yet.", body))
else:
    m0 = done[0][3]
    story.append(Paragraph(
        f"Every model is scored once on the same <b>{m0['test_photos']:,} Chilean test photos from "
        f"{m0['test_observations']:,} observations</b> that no model trained on. Settings (the prior's weight, the "
        "probe's regularisation) are chosen on the validation split. The 95% interval resamples whole "
        "observations. <i>Per-species</i> is the mean of each species' top-1, so rare species count as much as "
        "common ones.", body))
    rows = [["Model", "Input", "Top-1", "95% interval", "Top-5", "Per-species", "+ place & season"]]
    for k, model, inp, m in done:
        io, wp = m["image_only"], m["with_prior"]
        ci = io.get("top1_ci", [float("nan")] * 2)
        rows.append([model, inp, pct(io["top1"]), f"{pct(ci[0])} – {pct(ci[1])}", pct(io["top5"]),
                     pct(io.get("mean_per_species_top1", float("nan"))), pct(wp["top1"])])
    story.append(Spacer(1, 4))
    story.append(table(rows, [48 * mm, 28 * mm, 14 * mm, 27 * mm, 14 * mm, 21 * mm, 22 * mm], align_right_from=2))
    story.append(Paragraph(f"The place-and-season prior alone gets {pct(m0['prior_alone']['top1'])} top-1.", small))

    # chart of top-1 per run
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(done) + 0.7))
    labels = [f"{model}\n({inp})" for _, model, inp, _ in done]
    vals = [100 * m["image_only"]["top1"] for *_, m in done]
    ax.barh(range(len(done)), vals, color=[ORANGE if "crop" in k else BLUE for k, *_ in done], height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(len(done)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Top-1 accuracy on the Chilean test photos (%)")
    ax.xaxis.grid(True, color=GRID)
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(TMP / "runs.png", dpi=200)
    plt.close(fig)
    story.append(Spacer(1, 4))
    story.append(Image(str(TMP / "runs.png"), width=165 * mm, height=165 * mm * (0.45 * len(done) + 0.7) / 6.6))

    # --- Safety ---
    story.append(Paragraph("Safety: are deadly mushrooms recognised as deadly?", h3))
    story.append(Paragraph(
        "For photos of the three deadly species, how often the top guess is a deadly species, and how often "
        "one is among the top 3 (the app will show a warning in either case). The Chilean test set holds few "
        "deadly photos; the worldwide death caps (never trained on) are a larger check for that one species.", body))
    rows = [["Model", "Input", "Chile photos", "top-1 deadly", "deadly in top-3", "World death caps",
             "top-1 deadly", "in top-3"]]
    for k, model, inp, m in done:
        s, w = m.get("safety_test", {}), m.get("safety_world", {})
        rows.append([model, inp, s.get("photos", "–"), pct(s["top1_is_deadly"]) if s.get("photos") else "–",
                     pct(s["deadly_in_top3"]) if s.get("photos") else "–", w.get("photos", "–"),
                     pct(w["top1_is_deadly"]) if w.get("photos") else "–",
                     pct(w["deadly_in_top3"]) if w.get("photos") else "–"])
    story.append(table(rows, [42 * mm, 26 * mm, 16 * mm, 16 * mm, 17 * mm, 20 * mm, 16 * mm, 16 * mm], align_right_from=2))

    # --- Best run: hardest species and confusions ---
    best_k, best_model, best_inp, best_m = max(done, key=lambda d: d[3]["image_only"]["top1"])
    per = pd.read_csv(REPO / "runs" / best_k / "per_species.csv")
    pairs = pd.read_csv(REPO / "runs" / best_k / "confused_pairs.csv")
    best_title = Paragraph(f"Best model so far: {best_model} ({best_inp})", h3)
    sci = species.set_index("taxon_id")["scientific_name"]
    per["species"] = per["taxon_id"].map(sci)
    per = per.sort_values("top1")
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    worst = per.head(12)
    ax.barh(range(len(worst)), 100 * worst.top1, color=BLUE, height=0.65)
    for i, (v, n) in enumerate(zip(worst.top1, worst.test_photos)):
        ax.text(100 * v + 1, i, f"{100 * v:.0f}%  (n={n})", va="center", fontsize=7.5)
    ax.set_yticks(range(len(worst)), [f"{s}" for s in worst.species], fontsize=7.5, style="italic")
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Top-1 on test photos (%), the 12 hardest species")
    ax.xaxis.grid(True, color=GRID)
    clean_axes(ax)
    fig.tight_layout()
    fig.savefig(TMP / "hardest.png", dpi=200)
    plt.close(fig)
    story.append(KeepTogether([best_title, Image(str(TMP / "hardest.png"), width=165 * mm, height=165 * mm * 2.6 / 6.6)]))
    to_sci = {(r.name_en if isinstance(r.name_en, str) else r.scientific_name): r.scientific_name for r in species.itertuples()}
    rows = [["True species", "Predicted as", "Test photos"]] + [
        [Paragraph(f"<i>{to_sci.get(a, a)}</i>", small), Paragraph(f"<i>{to_sci.get(b, b)}</i>", small), int(c)]
        for a, b, c in pairs.head(8).itertuples(index=False)]
    story.append(KeepTogether([Paragraph("Most frequent confusions (best model, test photos)", h3),
                               table(rows, [70 * mm, 70 * mm, 25 * mm], align_right_from=2)]))

# --- Data ---------------------------------------------------------------------------------------
story.append(Paragraph("Data", h2))
by_country = splits.groupby("country").agg(photos=("photo_id", "size"), obs=("observation_id", "nunique"))
by_split = splits.groupby("split").agg(photos=("photo_id", "size"), obs=("observation_id", "nunique"))
story.append(Paragraph(
    f"<b>{len(species)} species</b>: the {int((~species.worldwide_topup).sum())} Chilean fungi with at least 100 "
    f"research-grade iNaturalist observations (lichens left out), plus the death cap as a safety species. "
    f"<b>{len(splits):,} photos from {splits.observation_id.nunique():,} observations</b>, all Creative Commons, "
    "each with its credit.", body))
rows = [["Source", "Observations", "Photos", "Used for"]]
use = {"CL": "train / validation / test", "AR": "train only (tops up rare species)",
       "WORLD": "death cap: train, and the test_world safety check"}
names = {"CL": "Chile", "AR": "Argentina", "WORLD": "Rest of the world"}
for c in ("CL", "AR", "WORLD"):
    if c in by_country.index:
        rows.append([names[c], f"{by_country.loc[c, 'obs']:,}", f"{by_country.loc[c, 'photos']:,}", use[c]])
story.append(table(rows, [35 * mm, 25 * mm, 20 * mm, 85 * mm], align_right_from=1, align_right_to=2))
story.append(Spacer(1, 6))
rows = [["Split", "Observations", "Photos"]]
for s in ("train", "val", "test", "test_world"):
    if s in by_split.index:
        rows.append([s, f"{by_split.loc[s, 'obs']:,}", f"{by_split.loc[s, 'photos']:,}"])
story.append(table(rows, [35 * mm, 25 * mm, 20 * mm]))
story.append(Paragraph("The split is by observation: photos of one mushroom (cap, gills, stem) never sit on both "
                       "sides. Validation and test are Chilean only.", small))

# observations per species chart
cnt = splits[splits.country == "CL"].groupby("taxon_id").observation_id.nunique()
ar = splits[splits.country != "CL"].groupby("taxon_id").observation_id.nunique()
order = species.assign(cl=species.taxon_id.map(cnt).fillna(0), ar=species.taxon_id.map(ar).fillna(0)).sort_values("cl")
fig, ax = plt.subplots(figsize=(6.6, 6.0))
y = range(len(order))
ax.barh(y, order.cl, color=BLUE, height=0.7, label="Chile")
ax.barh(y, order.ar, left=order.cl, color=ORANGE, height=0.7, label="Argentina / rest of world (train only)")
ax.set_yticks(list(y), order.scientific_name, fontsize=5.6, style="italic")
ax.set_xlabel("Observations used")
ax.xaxis.grid(True, color=GRID)
ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
clean_axes(ax)
fig.tight_layout()
fig.savefig(TMP / "species.png", dpi=200)
plt.close(fig)
story.append(KeepTogether([Paragraph("Observations per species", h3),
                           Image(str(TMP / "species.png"), width=155 * mm, height=155 * mm * 6.0 / 6.6)]))

# --- Safety data ---
story.append(PageBreak())
story.append(Paragraph("Toxicity information", h2))
story.append(Paragraph(
    "Source: Waldo Lazo, <i>Hongos de Chile: Atlas micológico</i>, 2nd ed. (2016), pp. 277–303, cited by page "
    "in species_info.csv. <b>suspect</b> means the atlas warns about the whole genus. An empty value is not "
    "\"safe\": every result in the app carries the general warning never to eat a wild mushroom identified "
    "by an app.", body))
rows = [["Species", "Chilean name", "Level", "Source"]]
order_lvl = {"deadly": 0, "toxic": 1, "mild": 2, "suspect": 3}
tox = info[info.toxicity != ""].assign(o=lambda d: d.toxicity.map(order_lvl)).sort_values(["o", "scientific_name"])
for r in tox.itertuples():
    src = r.toxicity_source.replace("Lazo 2016, Hongos de Chile: Atlas micológico (2nd ed.), ", "Lazo ")
    rows.append([Paragraph(f"<i>{r.scientific_name}</i>", small), Paragraph(r.name_es or "–", small), r.toxicity,
                 Paragraph(src, small)])
t = table(rows, [42 * mm, 30 * mm, 15 * mm, 83 * mm], align_right_from=9)
t.setStyle(TableStyle([("TEXTCOLOR", (2, 1), (2, 3), colors.HexColor(RED)), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
story.append(t)
review = info[info.notes.str.contains("Toxicity needs review")]
if len(review):
    story.append(Paragraph("Still without a source: " + ", ".join(f"<i>{n}</i>" for n in review.scientific_name)
                           + ".", small))

# --- Log ------------------------------------------------------------------------------------------
story.append(Paragraph("Progress log", h2))
for e in reversed(json.loads((REPO / "reports/progress_log.json").read_text(encoding="utf-8"))):
    story.append(KeepTogether([Paragraph(f"{e['date']} · {e['title']}", h3), Paragraph(e["text"], body)]))


def footer(canvas, doc):
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(18 * mm, 10 * mm, "Chile Fungi ID · progress report")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                  bottomMargin=16 * mm, title="Chile Fungi ID: progress report").build(story, onFirstPage=footer,
                                                                                      onLaterPages=footer)
print(f"-> {OUT}")

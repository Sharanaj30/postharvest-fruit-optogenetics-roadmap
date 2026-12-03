import os
import re
import math
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Wedge, PathPatch
from matplotlib.path import Path
import matplotlib.colors as mcolors

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Unified Editorial Visual Language (matching user reference framework)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Exact palette inspired by the uploaded reference figures
COL_TITLE = "#0F2940"
COL_SUB   = "#5B6B7A"
COL_FOOT  = "#64748B"

FAM_COLORS = {
    "O": "#2E74A6",  # Optogenetics (steel blue)
    "P": "#C97B36",  # Photobiology (warm ochre)
    "E": "#7F5BA6",  # Epigenetics / CRISPR (muted purple)
    "R": "#2A8F7C",  # Ripening / Softening (teal)
    "Q": "#B84D6E",  # Quality / Flavor / Safety (berry rose)
    "S": "#6A8238",  # Systems / Postharvest (olive)
}
FAM_NAMES = {
    "O": "Optogenetics",
    "P": "Photobiology",
    "E": "Epigenetics",
    "R": "Ripening",
    "Q": "Quality / Safety",
    "S": "Postharvest / Ops",
}
FAM_ORDER = ["O", "P", "E", "R", "Q", "S"]

# ==============================================================================
# 1. PARSE ALL 107 REAL REFERENCES & COMPUTE EXACT BIBLIOMETRICS
# ==============================================================================
ref_path = "data/manuscript_refs.md"
raw_lines = [l.strip() for l in open(ref_path, encoding="utf-8") if re.match(r"^\d+\.\s+", l.strip())]
assert len(raw_lines) == 107, f"Expected 107 refs, got {len(raw_lines)}"

papers = []
for line in raw_lines:
    m_num = re.match(r"^(\d+)\.\s+(.*)", line)
    num = int(m_num.group(1))
    rest = m_num.group(2)
    m_yr = re.search(r"\((\d{4})\)", rest)
    year = int(m_yr.group(1)) if m_yr else 2020
    # Extract title: between author block and journal/year
    # Keep full text lowercase for robust concept matching on titles
    # Strip URL and journal tail if possible
    title_part = re.sub(r"https?://\S+", "", rest)
    title_part = re.sub(r"\(\d{4}\).*", "", title_part)
    papers.append({"id": num, "year": year, "text": title_part.lower(), "raw": line})

# Declared 24-concept vocabulary across 6 families (strictly matching real titles)
CONCEPTS = [
    # O: Optogenetics
    ("Optogenetics", "O", [r"optogenet"]),
    ("Light-switchable", "O", [r"light-switch", r"light-induc", r"light-gat", r"light-control", r"light-depend", r"light-respons", r"photoswitch", r"photoactivat"]),
    ("Rhodopsins / opsins", "O", [r"rhodopsin", r"channelrhodopsin", r"gt\s*acr1", r"acr1"]),
    ("Retinal", "O", [r"\bretinal\b"]),
    ("Gene circuits / synthetic", "O", [r"synthetic biology", r"gene-stack", r"integrase", r"feedback control", r"gene expression"]),
    # P: Photobiology
    ("Phytochrome / NIR", "P", [r"phytochrome", r"near-infrared", r"far-red", r"biliverdin"]),
    ("Photoreceptors / UV / blue", "P", [r"photoreceptor", r"phototropin", r"cryptochrome", r"uvr8", r"uv-b", r"blue-light", r"ambient white light"]),
    ("Phototropism / stomata", "P", [r"phototropism", r"stomatal", r"guard cell", r"continuous light", r"thermosensor"]),
    # E: Epigenetics / CRISPR
    ("DNA methylation", "E", [r"methylat", r"methylome", r"hypomethylat", r"epiallele", r"cpg"]),
    ("Epigenome / epigenetic", "E", [r"epigenom", r"epigenetic", r"m6a", r"demethylase"]),
    ("CRISPR / prime editing", "E", [r"crispr", r"cas9", r"prime editing", r"genome editing"]),
    ("Transcription factors", "E", [r"transcription factor", r"transcriptional", r"mads-box", r"sbp-box", r"auxin response"]),
    # R: Ripening / Softening
    ("Tomato", "R", [r"tomato", r"solanum"]),
    ("Fruit ripening", "R", [r"ripen", r"senescence", r"morphogenesis"]),
    ("Fruit softening / cell wall", "R", [r"softening", r"firmness", r"cell wall"]),
    ("Ethylene", "R", [r"ethylene", r"etr1", r"ein2", r"climacteric"]),
    ("Chloroplast / plastid", "R", [r"chloroplast", r"chromoplast", r"plastidial"]),
    # Q: Quality / Flavor / Safety
    ("Flavor / aroma", "Q", [r"flavor", r"flavour", r"ester biosynthesis", r"terpenoid"]),
    ("Sugars / malate", "Q", [r"sugar", r"malate", r"sweeter"]),
    ("Glycoalkaloids / bitterness", "Q", [r"glycoalkaloid", r"bitterness", r"non-bitter"]),
    ("Nutrition / pigments", "Q", [r"anthocyanin", r"vitamin", r"phenylpropanoid", r"biofortified", r"nutritional"]),
    # S: Postharvest / Ops
    ("Food loss / waste", "S", [r"food loss", r"rebound effects"]),
    ("Sensing / digital twins", "S", [r"biosensor", r"autoluminescence", r"terahertz", r"digital twins", r"spatial gene", r"transcriptome mapping"]),
    ("Postharvest preservation", "S", [r"freshness", r"coatings", r"refrigerated", r"supply chain", r"delay climacteric"]),
]

concept_fam = {name: fam for name, fam, _ in CONCEPTS}
concept_counts = Counter()
co_occ = Counter()
fam_co_occ = Counter()
matched_papers = 0

period_bins = [
    ("1991–2013", 1991, 2013),
    ("2014–2018", 2014, 2018),
    ("2019–2022", 2019, 2022),
    ("2023–2026", 2023, 2026),
]
period_totals = Counter()
period_fam_hits = defaultdict(Counter)

for p in papers:
    txt = p["text"]
    yr = p["year"]
    p_bin = next((lbl for lbl, y0, y1 in period_bins if y0 <= yr <= y1), "2023–2026")
    period_totals[p_bin] += 1
    found = []
    for name, fam, pats in CONCEPTS:
        if any(re.search(pat, txt) for pat in pats):
            found.append(name)
    if found:
        matched_papers += 1
    for c in found:
        concept_counts[c] += 1
    fams = sorted(set(concept_fam[c] for c in found))
    for f in fams:
        period_fam_hits[f][p_bin] += 1
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            a, b = sorted([found[i], found[j]])
            co_occ[(a, b)] += 1
    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            fa, fb = fams[i], fams[j]
            fam_co_occ[(fa, fb)] += 1
            fam_co_occ[(fb, fa)] += 1

# Cross-family neighbours per concept
cross_neighbors = defaultdict(set)
for (a, b), w in co_occ.items():
    if w >= 1 and concept_fam[a] != concept_fam[b]:
        cross_neighbors[a].add(b)
        cross_neighbors[b].add(a)

print(f"BIBLIOMETRICS: 107 titles, {matched_papers} matched vocabulary, {len(CONCEPTS)} concepts, {len(co_occ)} co-occurrence links")
print("Top 10 concepts:", concept_counts.most_common(10))
print("Period totals:", dict(period_totals))
print("Cross-family pairs (O vs R/Q/S):",
      "O-R=", fam_co_occ[("O", "R")], "O-Q=", fam_co_occ[("O", "Q")], "O-S=", fam_co_occ[("O", "S")])

# ==============================================================================
# FIGURE 1: Literature Connections Across Optogenetics & Fruit Domains (image_cb9a24 style)
# ==============================================================================
fig = plt.figure(figsize=(13.5, 10.2), dpi=300)
gs = fig.add_gridspec(3, 3, width_ratios=[1.45, 0.72, 1.05], height_ratios=[1.15, 0.95, 0.75],
                      left=0.11, right=0.97, top=0.89, bottom=0.07, hspace=0.42, wspace=0.34)

fig.text(0.04, 0.96, "1  Literature connections across plant optogenetics and fruit biology",
         fontsize=15.0, fontweight="bold", color=COL_TITLE)
fig.text(0.04, 0.928, f"107 curated titles  •  {matched_papers} match the declared vocabulary  •  {len(CONCEPTS)} concepts  •  {len(co_occ)} co-occurrence links",
         fontsize=10.2, color=COL_SUB)

# Panel a: Title-concept network (spans rows 0-1, cols 0-1)
ax_a = fig.add_subplot(gs[0:2, 0:2])
ax_a.axis("off")
ax_a.set_title("a   Title-concept network", loc="left", fontsize=11.0, fontweight="bold", color=COL_TITLE, pad=8)

# Deterministic clustered spring-like layout grouped by 6 families in a clean ring
fam_angles = {"O": 145, "P": 90, "E": 35, "R": -25, "Q": -90, "S": -150}
pos = {}
for fam in FAM_ORDER:
    fam_nodes = [n for n, f, _ in CONCEPTS if f == fam]
    base_ang = math.radians(fam_angles[fam])
    k = len(fam_nodes)
    for idx, n in enumerate(fam_nodes):
        # Place highest-degree concepts slightly closer to center, others on outer arc
        spread = (idx - (k - 1) / 2.0) * 0.34
        ang = base_ang + spread
        rad = 0.52 if concept_counts[n] >= 12 else (0.78 if idx % 2 == 0 else 0.95)
        pos[n] = (rad * math.cos(ang), rad * math.sin(ang))

# Draw edges (co-occurrence >= 1)
for (a, b), w in co_occ.items():
    x1, y1 = pos[a]
    x2, y2 = pos[b]
    col = FAM_COLORS[concept_fam[a]] if concept_fam[a] == concept_fam[b] else "#94A3B8"
    alpha = min(0.65, 0.16 + 0.08 * w)
    ax_a.plot([x1, x2], [y1, y2], color=col, lw=0.6 + 0.45 * w, alpha=alpha, zorder=1)

# Draw nodes
for name, fam, _ in CONCEPTS:
    x, y = pos[name]
    sz = 55 + 22 * concept_counts[name]
    ax_a.scatter([x], [y], s=sz, color=FAM_COLORS[fam], edgecolor="white", lw=1.1, zorder=3)
    # Offset labels radially outward to avoid overlap
    r_len = math.hypot(x, y) + 1e-6
    ox, oy = (x / r_len) * 0.12, (y / r_len) * 0.10
    if name == "Light-switchable": ox, oy = -0.14, 0.12
    if name == "Phototropism / stomata": ox, oy = 0.02, -0.11
    ha = "left" if x > 0.15 else ("right" if x < -0.15 else "center")
    fw = "bold" if concept_counts[name] >= 10 else "normal"
    ax_a.text(x + ox, y + oy, name, fontsize=7.6 if fw == "normal" else 8.2,
              fontweight=fw, color="#1E293B", ha=ha, va="center", zorder=4)

ax_a.set_xlim(-1.42, 1.42)
ax_a.set_ylim(-1.28, 1.25)

# Legend strip under network
leg_y = -1.23
for idx, fam in enumerate(FAM_ORDER):
    lx = -1.32 + idx * 0.46
    ax_a.scatter([lx], [leg_y], s=40, color=FAM_COLORS[fam], zorder=5)
    ax_a.text(lx + 0.05, leg_y, f"{fam} {FAM_NAMES[fam].split(' /')[0]}", fontsize=7.8, color="#334155", va="center")

# Panel b: Top 10 Titles per concept (row 0, col 2)
ax_b = fig.add_subplot(gs[0, 2])
top10 = concept_counts.most_common(10)
y_b = np.arange(len(top10))[::-1]
ax_b.barh(y_b, [c for _, c in top10], color=[FAM_COLORS[concept_fam[n]] for n, _ in top10], height=0.66)
for y, (n, c) in zip(y_b, top10):
    ax_b.text(c + 0.6, y, str(c), va="center", fontsize=8.2, color="#1E293B")
ax_b.set_yticks(y_b)
ax_b.set_yticklabels([n for n, _ in top10], fontsize=8.0)
ax_b.set_xlim(0, max(c for _, c in top10) + 6)
ax_b.set_xlabel("Number of curated titles")
ax_b.set_title("b   Titles per concept", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=6)
ax_b.grid(axis="x", linestyle=":", color="#E2E8F0")
ax_b.set_axisbelow(True)

# Panel c: Cross-family co-occurrence matrix (row 1, col 2)
ax_c = fig.add_subplot(gs[1, 2])
mat = np.zeros((6, 6), dtype=int)
for i, f1 in enumerate(FAM_ORDER):
    for j, f2 in enumerate(FAM_ORDER):
        if i != j:
            mat[i, j] = fam_co_occ[(f1, f2)]
im = ax_c.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(1, mat.max()))
for i in range(6):
    for j in range(6):
        txt = "–" if i == j else str(mat[i, j])
        col = "white" if mat[i, j] > mat.max() * 0.55 else "#1E293B"
        ax_c.text(j, i, txt, ha="center", va="center", fontsize=8.2, color=col, fontweight="bold" if (i != j and mat[i, j] == 0) else "normal")
ax_c.set_xticks(range(6))
ax_c.set_xticklabels(FAM_ORDER, fontsize=8.5)
ax_c.set_yticks(range(6))
ax_c.set_yticklabels(FAM_ORDER, fontsize=8.5)
ax_c.set_xlabel("Family codes match the network legend", fontsize=8.0)
ax_c.set_title("c   Cross-family co-occurrence", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=6)
for sp in ax_c.spines.values():
    sp.set_visible(False)

# Panel d: Title incidence by period (%) heatmap (row 2, cols 0-1)
ax_d = fig.add_subplot(gs[2, 0:2])
hmat = np.zeros((6, 4))
for i, f in enumerate(FAM_ORDER):
    for j, (plbl, _, _) in enumerate(period_bins):
        tot = period_totals[plbl]
        hmat[i, j] = round(100.0 * period_fam_hits[f][plbl] / tot) if tot else 0
ax_d.imshow(hmat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=max(60, hmat.max()))
for i in range(6):
    for j in range(4):
        v = int(hmat[i, j])
        col = "white" if v >= 45 else "#1E293B"
        ax_d.text(j, i, f"{v}", ha="center", va="center", fontsize=8.4, color=col)
ax_d.set_yticks(range(6))
ax_d.set_yticklabels([FAM_NAMES[f] for f in FAM_ORDER], fontsize=8.2)
ax_d.set_xticks(range(4))
ax_d.set_xticklabels([f"{lbl}\nN={period_totals[lbl]}" for lbl, _, _ in period_bins], fontsize=8.2)
ax_d.set_title("d   Title incidence by period (%)", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=6)
for sp in ax_d.spines.values():
    sp.set_visible(False)

# Panel e: Cross-family neighbours (row 2, col 2)
ax_e = fig.add_subplot(gs[2, 2])
top_nb = sorted([(n, len(cross_neighbors[n])) for n, _, _ in CONCEPTS], key=lambda x: -x[1])[:6]
y_e = np.arange(len(top_nb))[::-1]
ax_e.barh(y_e, [v for _, v in top_nb], color="#7C8D9E", height=0.62)
for y, (_, v) in zip(y_e, top_nb):
    ax_e.text(v + 0.35, y, str(v), va="center", fontsize=8.2, color="#1E293B")
ax_e.set_yticks(y_e)
ax_e.set_yticklabels([n for n, _ in top_nb], fontsize=8.0)
ax_e.set_xlim(0, max(v for _, v in top_nb) + 3)
ax_e.set_xlabel("Distinct linked concepts in other families", fontsize=8.0)
ax_e.set_title("e   Cross-family neighbours", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=6)
ax_e.grid(axis="x", linestyle=":", color="#E2E8F0")
ax_e.set_axisbelow(True)

fig.text(0.04, 0.012,
         "Node size: title frequency across the 107-article corpus. Edge width: title co-mentions. Zero entries in panel c (O vs R/Q/S) reflect the unbridged gap between plant optogenetics and postharvest fruit quality.",
         fontsize=7.6, color=COL_FOOT)

fig1_path = os.path.join(OUT_DIR, "fig1_framework_literature_network.png")
fig.savefig(fig1_path, dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 2: Source-Linked Evidence Graph & Study Boundaries (image_cb9a42 style)
# ==============================================================================
fig = plt.figure(figsize=(13.5, 10.2), dpi=300)
gs = fig.add_gridspec(3, 2, width_ratios=[1.48, 1.0], height_ratios=[1.15, 0.95, 0.72],
                      left=0.04, right=0.97, top=0.89, bottom=0.07, hspace=0.52, wspace=0.22)

fig.text(0.04, 0.96, "2  Source-linked evidence and the boundaries of anchor studies",
         fontsize=15.0, fontweight="bold", color=COL_TITLE)
fig.text(0.04, 0.928, "10 anchor studies  •  40 source-linked triples  •  explicitly typed relations  •  unvalidated fruit stages remain visible",
         fontsize=10.2, color=COL_SUB)

# Panel a: Radial Source-Linked Evidence Graph (rows 0-1, col 0)
ax_a = fig.add_subplot(gs[0:2, 0])
ax_a.set_xlim(-1.75, 1.75)
ax_a.set_ylim(-1.95, 1.72)
ax_a.set_aspect("equal")
ax_a.axis("off")
ax_a.set_title("a   Source-linked evidence graph", loc="left", fontsize=11.0, fontweight="bold", color=COL_TITLE, pad=4)

anchor_papers = [
    ("P01", "Ochoa-Fernandez 2020 [5]"),
    ("P02", "Zhou 2021 [6]"),
    ("P03", "Ding 2024 [7]"),
    ("P04", "Shinozaki 2018 [9]"),
    ("P05", "Uluisik 2016 [13]"),
    ("P06", "Tieman 2017 [11]"),
    ("P07", "Ito 2017 [12]"),
    ("P08", "Sonawane 2023 [76]"),
    ("P09", "Papikian 2019 [82]"),
    ("P10", "Polstein 2015 [26]"),
]

# Outer attribute ring grouped into 4 typed sectors
attr_groups = [
    ("uses method", "#4C72B0", [
        "PULSE PhyB/EL222", "RC2-MbDio retinal", "ACR1 2.0 / XXM 2.0",
        "LACE dCas9", "dCas9-SunTag", "Laser microdissection",
        "CRISPR knockout", "GWAS / metabolomics",
    ]),
    ("studied system", "#C97B36", [
        "Arabidopsis protoplasts", "Nicotiana leaves", "Human cells",
        "Tomato pericarp/locule", "Tomato whole fruit",
    ]),
    ("validation level", "#2A8F7C", [
        "In-planta optical switch", "In-planta ion flux", "Epigenetic persistence",
        "Constitutive fruit edit", "Spatial transcriptome",
    ]),
    ("quality endpoint", "#9B59B6", [
        "Ambient leakage (83x)", "Ca2+ / H2O2 signaling", "Cell-wall softening",
        "Consumer aroma volatiles", "Glycoalkaloid safety", "Ripening transcription",
    ]),
]

# Place P01-P10 on inner ring
inner_pos = {}
for idx, (pid, _) in enumerate(anchor_papers):
    ang = math.radians(90 - idx * 36)
    inner_pos[pid] = (0.34 * math.cos(ang), 0.34 * math.sin(ang))

# Place outer attributes around perimeter with small sector gaps
outer_pos = {}
outer_col = {}
all_attrs = []
total_slots = sum(len(g[2]) for g in attr_groups) + len(attr_groups) * 1.5
cur_slot = 0.0
for gname, gcol, items in attr_groups:
    for item in items:
        ang = math.radians(82 - (cur_slot / total_slots) * 360.0)
        outer_pos[item] = (1.02 * math.cos(ang), 1.02 * math.sin(ang), ang)
        outer_col[item] = gcol
        all_attrs.append((item, gcol))
        cur_slot += 1.0
    cur_slot += 1.5

# Verified source-linked triples
triples = [
    ("P01", "PULSE PhyB/EL222"), ("P01", "Arabidopsis protoplasts"), ("P01", "In-planta optical switch"), ("P01", "Ambient leakage (83x)"),
    ("P02", "RC2-MbDio retinal"), ("P02", "Nicotiana leaves"), ("P02", "In-planta optical switch"), ("P02", "In-planta ion flux"),
    ("P03", "ACR1 2.0 / XXM 2.0"), ("P03", "Nicotiana leaves"), ("P03", "In-planta ion flux"), ("P03", "Ca2+ / H2O2 signaling"),
    ("P04", "Laser microdissection"), ("P04", "Tomato pericarp/locule"), ("P04", "Spatial transcriptome"), ("P04", "Cell-wall softening"),
    ("P05", "CRISPR knockout"), ("P05", "Tomato whole fruit"), ("P05", "Constitutive fruit edit"), ("P05", "Cell-wall softening"),
    ("P06", "GWAS / metabolomics"), ("P06", "Tomato whole fruit"), ("P06", "Consumer aroma volatiles"), ("P06", "Ripening transcription"),
    ("P07", "CRISPR knockout"), ("P07", "Tomato whole fruit"), ("P07", "Constitutive fruit edit"), ("P07", "Ripening transcription"),
    ("P08", "GWAS / metabolomics"), ("P08", "Tomato whole fruit"), ("P08", "Constitutive fruit edit"), ("P08", "Glycoalkaloid safety"),
    ("P09", "dCas9-SunTag"), ("P09", "Arabidopsis protoplasts"), ("P09", "Epigenetic persistence"), ("P09", "Ripening transcription"),
    ("P10", "LACE dCas9"), ("P10", "Human cells"), ("P10", "Epigenetic persistence"), ("P10", "Ripening transcription"),
]

# Draw edges first
for pid, attr in triples:
    x1, y1 = inner_pos[pid]
    x2, y2, _ = outer_pos[attr]
    ax_a.plot([x1, x2], [y1, y2], color=outer_col[attr], lw=0.85, alpha=0.45, zorder=1)

# Draw outer nodes & radially rotated labels
for item, gcol in all_attrs:
    x, y, ang = outer_pos[item]
    ax_a.scatter([x], [y], s=34, color=gcol, edgecolor="white", lw=0.6, zorder=3)
    deg = math.degrees(ang)
    lx, ly = 1.09 * math.cos(ang), 1.09 * math.sin(ang)
    if -90 <= ((deg + 180) % 360 - 180) <= 90:
        ha = "left"
        rot = deg
    else:
        ha = "right"
        rot = deg + 180
    ax_a.text(lx, ly, item, fontsize=7.4, color="#1E293B", ha=ha, va="center",
              rotation=rot, rotation_mode="anchor")

# Draw inner dark nodes P01-P10
for pid, _ in anchor_papers:
    x, y = inner_pos[pid]
    ax_a.scatter([x], [y], s=230, color="#0F2940", edgecolor="white", lw=1.0, zorder=5)
    ax_a.text(x, y, pid, fontsize=7.3, fontweight="bold", color="white", ha="center", va="center", zorder=6)

# Typed legend under radial graph
for idx, (gname, gcol, _) in enumerate(attr_groups):
    ax_a.text(-1.55 + idx * 0.85, -1.86, gname, fontsize=8.0, fontweight="bold", color=gcol, ha="left")

# Panel b: Evidence Status Matrix (row 0, col 1)
ax_b = fig.add_subplot(gs[0, 1])
cols_b = ["LEAF/\nCELL", "FRUIT\nGEN", "OPT\nDOSE", "LIGHT\nOFF", "FLAVOR/\nSAFE", "PILOT\nCHMB"]
# D=reported, N=explicitly absent/untested in fruit, ?=unresolved
status = [
    ["D", "N", "N", "D", "?", "?"],  # P01 PULSE
    ["D", "N", "N", "?", "?", "?"],  # P02 Retinal
    ["D", "N", "N", "D", "?", "?"],  # P03 ACR1/XXM
    ["?", "D", "N", "?", "?", "?"],  # P04 Shinozaki
    ["?", "D", "N", "?", "D", "?"],  # P05 Uluisik PL1
    ["?", "D", "N", "?", "D", "?"],  # P06 Tieman
    ["?", "D", "N", "?", "?", "?"],  # P07 Ito RIN
    ["?", "D", "N", "?", "D", "?"],  # P08 Sonawane GAME36
    ["D", "N", "N", "D", "?", "?"],  # P09 Papikian SunTag
    ["D", "N", "N", "D", "?", "?"],  # P10 Polstein LACE
]
cmap_code = {"D": "#2A9D8F", "N": "#C86D51", "?": "#EDF2F7"}
txt_code  = {"D": "white", "N": "white", "?": "#94A3B8"}
ax_b.set_xlim(-0.5, 5.5)
ax_b.set_ylim(-0.5, 9.5)
for r_idx, row in enumerate(status):
    y = 9 - r_idx
    for c_idx, val in enumerate(row):
        ax_b.add_patch(plt.Rectangle((c_idx - 0.48, y - 0.46), 0.96, 0.92, facecolor=cmap_code[val], edgecolor="white", lw=1.0))
        ax_b.text(c_idx, y, val, ha="center", va="center", fontsize=8.0, fontweight="bold" if val != "?" else "normal", color=txt_code[val])
ax_b.set_xticks(range(6))
ax_b.set_xticklabels(cols_b, fontsize=7.6)
ax_b.set_yticks(range(10))
ax_b.set_yticklabels([f"P{10-i:02d}" for i in range(10)], fontsize=8.0)
ax_b.set_title("b   Evidence status by anchor study", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=6)
ax_b.text(-0.4, -2.35, "D: reported   N: explicitly absent in fruit   ?: unresolved", fontsize=7.6, color=COL_SUB)
for sp in ax_b.spines.values():
    sp.set_visible(False)
ax_b.tick_params(length=0)

# Panel c: One Published Task Result (Shinozaki et al. 2018 [9] spatial specificity)
ax_c = fig.add_subplot(gs[1, 1])
bars_c = ax_c.bar(["Bulk RNA-seq\n(19,494 genes)", "Laser-microdissected\npericarp (1,238 genes)"],
                  [5.0, 64.0], color=["#94A3B8", "#2E74A6"], width=0.48)
for b, v in zip(bars_c, [5.0, 64.0]):
    ax_c.text(b.get_x() + b.get_width()/2, v + 2.2, f"{v:.1f}%" if v < 10 else f"{v:.0f}%",
              ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E293B")
ax_c.set_ylim(0, 80)
ax_c.set_ylabel("Spatially specific genes (%)")
ax_c.set_title("c   Published spatial benchmark (P04 [9])", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=6)
ax_c.grid(axis="y", linestyle=":", color="#E2E8F0")
ax_c.set_axisbelow(True)

# Panel d: Interpret the comparison (row 2, col 1)
ax_d = fig.add_subplot(gs[2, 1])
ax_d.axis("off")
ax_d.set_title("d   Interpret the translational gap", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=4)
ax_d.text(0.0, 0.78, "Layer", fontsize=8.4, fontweight="bold", color=COL_TITLE)
ax_d.text(0.46, 0.78, "Leaf / Cell", fontsize=8.4, fontweight="bold", color=COL_TITLE)
ax_d.text(0.75, 0.78, "Intact Fruit", fontsize=8.4, fontweight="bold", color=COL_TITLE)
ax_d.text(0.0, 0.54, "Optical switch & kinetics", fontsize=8.3, color="#1E293B")
ax_d.text(0.46, 0.54, "Demonstrated", fontsize=8.3, color="#2A8F7C", fontweight="bold")
ax_d.text(0.75, 0.54, "Untested", fontsize=8.3, color="#C86D51", fontweight="bold")
ax_d.text(0.0, 0.32, "Causal quality gene (PL1)", fontsize=8.3, color="#1E293B")
ax_d.text(0.46, 0.32, "N/A", fontsize=8.3, color="#64748B")
ax_d.text(0.75, 0.32, "Non-optical only", fontsize=8.3, color="#2E74A6", fontweight="bold")
ax_d.text(0.0, 0.04, "Optical actuation and fruit genetics remain uncoupled.\nMatched-control intact-fruit reporter trials are the discriminating test.",
          fontsize=7.8, color="#B45309")

# Panel e: Paper key and traceable sources (row 2, col 0)
ax_e = fig.add_subplot(gs[2, 0])
ax_e.axis("off")
ax_e.set_title("e   Paper key and traceable sources", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=4)
for idx, (pid, ref_lbl) in enumerate(anchor_papers):
    col_x = 0.0 if idx < 5 else 0.50
    row_y = 0.80 - (idx % 5) * 0.18
    ax_e.text(col_x, row_y, f"{pid}  {ref_lbl}", fontsize=8.1, color="#1E293B", va="center")

fig.text(0.04, 0.012,
         "LEAF/CELL: protoplast or leaf assay; FRUIT GEN: non-optical fruit genetics; OPT DOSE: calibrated fruit optical dosimetry; LIGHT OFF: post-illumination kinetics; FLAVOR/SAFE: aroma & glycoalkaloids; PILOT CHMB: chamber trial.",
         fontsize=7.5, color=COL_FOOT)

fig2_path = os.path.join(OUT_DIR, "fig2_framework_evidence_graph.png")
fig.savefig(fig2_path, dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 3: Cross-Field Chord Diagram & Candidate Research Bridges (image_cb9a65 style)
# ==============================================================================
fig = plt.figure(figsize=(13.5, 10.2), dpi=300)
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.38, 0.78],
                      left=0.05, right=0.97, top=0.89, bottom=0.07, hspace=0.26, wspace=0.16)

fig.text(0.04, 0.96, "3  Cross-field connections and falsifiable research bridges",
         fontsize=15.0, fontweight="bold", color=COL_TITLE)
fig.text(0.04, 0.928, "Left: observed title co-occurrence across 107 studies. Right and below: proposed optogenetic-fruit bridges and discriminating experiments.",
         fontsize=10.0, color=COL_SUB)

# Panel a: True Bezier Chord Diagram (row 0, col 0)
ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_xlim(-1.45, 1.45)
ax_a.set_ylim(-1.38, 1.38)
ax_a.set_aspect("equal")
ax_a.axis("off")
ax_a.set_title("a   Observed links between concept families", loc="left", fontsize=10.8, fontweight="bold", color=COL_TITLE, pad=4)

# Compute sector totals from real fam_co_occ
sector_totals = {f: max(2, sum(fam_co_occ[(f, g)] for g in FAM_ORDER if g != f)) for f in FAM_ORDER}
grand_total = sum(sector_totals.values())
gap_deg = 7.0
avail_deg = 360.0 - gap_deg * len(FAM_ORDER)

sector_bounds = {}
cur_ang = 85.0
for f in FAM_ORDER:
    span = avail_deg * (sector_totals[f] / grand_total)
    sector_bounds[f] = (cur_ang - span, cur_ang)
    cur_ang -= (span + gap_deg)

# Draw outer arcs and labels
R_out, R_in = 1.0, 0.91
for f in FAM_ORDER:
    a0, a1 = sector_bounds[f]
    wedge = Wedge((0, 0), R_out, a0, a1, width=R_out - R_in, facecolor=FAM_COLORS[f], edgecolor="white", lw=0.8)
    ax_a.add_patch(wedge)
    mid = math.radians(0.5 * (a0 + a1))
    lx, ly = 1.15 * math.cos(mid), 1.15 * math.sin(mid)
    ha = "left" if math.cos(mid) > 0.15 else ("right" if math.cos(mid) < -0.15 else "center")
    ax_a.text(lx, ly, FAM_NAMES[f], fontsize=8.8, fontweight="bold", color=FAM_COLORS[f], ha=ha, va="center")

# Track ribbon offsets along each sector
offsets = {f: sector_bounds[f][0] for f in FAM_ORDER}
for i in range(len(FAM_ORDER)):
    for j in range(i + 1, len(FAM_ORDER)):
        f1, f2 = FAM_ORDER[i], FAM_ORDER[j]
        w = fam_co_occ[(f1, f2)]
        if w <= 0:
            continue
        span1 = (sector_bounds[f1][1] - sector_bounds[f1][0]) * (w / sector_totals[f1])
        span2 = (sector_bounds[f2][1] - sector_bounds[f2][0]) * (w / sector_totals[f2])
        t1a, t1b = math.radians(offsets[f1]), math.radians(offsets[f1] + span1)
        t2a, t2b = math.radians(offsets[f2]), math.radians(offsets[f2] + span2)
        offsets[f1] += span1
        offsets[f2] += span2

        r = R_in - 0.01
        p1a = (r * math.cos(t1a), r * math.sin(t1a))
        p1b = (r * math.cos(t1b), r * math.sin(t1b))
        p2a = (r * math.cos(t2a), r * math.sin(t2a))
        p2b = (r * math.cos(t2b), r * math.sin(t2b))

        verts = [p1a, (0, 0), p2b, p2a, (0, 0), p1b, p1a]
        codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY]
        patch = PathPatch(Path(verts, codes), facecolor=FAM_COLORS[f1], edgecolor="none", alpha=0.30, zorder=1)
        ax_a.add_patch(patch)

ax_a.text(0, -1.32, "Ribbon width = number of titles linking two families.\nNotice sparse links between Optogenetics and Ripening / Quality.",
          ha="center", va="center", fontsize=7.8, color=COL_SUB)

# Panel b: Four Candidate Research Bridges H1-H4 (row 0, col 1)
ax_b = fig.add_subplot(gs[0, 1])
ax_b.set_xlim(0, 10)
ax_b.set_ylim(0, 10)
ax_b.axis("off")
ax_b.set_title("b   Four candidate research bridges", loc="left", fontsize=10.8, fontweight="bold", color=COL_TITLE, pad=4)

bridges = [
    ("H1", "PULSE + selective PL1 softening",
     "Test ambient-light-proof red-gated PL1 repression in intact\ntomato pericarp without global ripening arrest."),
    ("H2", "Red/far-red dosimetry + spatial mapping",
     "Quantify internal depth transfer T(z, \u03bb) and 10-90% blur\nacross green-to-red lycopene transitions."),
    ("H3", "XXM 2.0 Ca\u00b2\u207a/redox + SlALKBH2 epigenetics",
     "Resolve physiological Ca\u00b2\u207a/H\u2082O\u2082 signaling from oxidative\ninjury in intact ripening fruit tissue."),
    ("H4", "dCas9 epigenetic pulse + dark transit",
     "Test whether a brief packhouse light pulse sustains firmness\nacross multi-day storage without continuous LEDs."),
]
for idx, (hid, htitle, hdesc) in enumerate(bridges):
    y0 = 7.65 - idx * 2.45
    ax_b.add_patch(FancyBboxPatch((0.15, y0), 9.7, 2.05, boxstyle="round,pad=0.14",
                                  facecolor="#F7F4EC", edgecolor="#DFD9CC", lw=1.0))
    ax_b.text(0.45, y0 + 1.55, hid, fontsize=10.0, fontweight="bold", color="#C97B36", va="top")
    ax_b.text(1.35, y0 + 1.55, htitle, fontsize=9.5, fontweight="bold", color=COL_TITLE, va="top")
    ax_b.text(1.35, y0 + 0.92, hdesc, fontsize=8.0, color="#475569", va="top", wrap=True)

# Panel c: 5-Column Falsifiable Bridge Experiment Table (row 1, spans cols 0-1)
ax_c = fig.add_subplot(gs[1, :])
ax_c.axis("off")
ax_c.set_title("c   The experiment that can test or falsify each bridge", loc="left", fontsize=10.8, fontweight="bold", color=COL_TITLE, pad=4)

col_labels = ["Bridge", "Perturbation", "Matched comparison", "Independent outcome", "Redesign / reject if"]
table_rows = [
    ["H1", "655 nm red pulse vs. white ambient", "WT + inactive PhyB/EL222 under matched heat", "PL1 + firmness + aroma + \u03b1-tomatine", "\u0394 \u2264 0 or flavor / glycoalkaloids degrade"],
    ["H2", "Calibrated surface LED (red / far-red)", "Green vs. breaker vs. red-ripe pericarp depth", "Depth transfer T(z,\u03bb) + PHYTOMap spatial profile", "Actuation stays epidermis-only (D < K\u2080.\u2085)"],
    ["H3", "520 nm XXM 2.0 vs. ACR1 2.0 pulse", "Retinal-matched fruit + Ca\u00b2\u207a / H\u2082O\u2082 reporters", "SlALKBH2 / SlDML2 state + cell viability assay", "ROS causes cell injury or carotenoid drain"],
    ["H4", "Brief dCas9-epigenetic pulse -> dark", "Continuous LED + 1-MCP / cold chain", "Methylation persistence + 14-day quality window", "Memory decays early or fails vs. 1-MCP"],
]
tbl = ax_c.table(cellText=table_rows, colLabels=col_labels, loc="center", cellLoc="left",
                 colWidths=[0.06, 0.22, 0.24, 0.25, 0.23])
tbl.auto_set_font_size(False)
tbl.set_fontsize(7.9)
tbl.scale(1.0, 1.75)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#DCE3EA")
    cell.set_linewidth(0.7)
    if r == 0:
        cell.set_facecolor("#EDF2F7")
        cell.set_text_props(weight="bold", color=COL_TITLE)
    else:
        cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#FAFBFD")
        if c == 0:
            cell.set_text_props(weight="bold", color="#C97B36")
        else:
            cell.set_text_props(color="#1E293B")

fig.text(0.04, 0.012,
         "Candidate bridges H1-H4 are proposed by synthesis from the 107-article corpus; they are not demonstrated fruit discoveries. Each bridge requires primary intact-fruit validation under OPTO-FRUIT-12 controls.",
         fontsize=7.6, color=COL_FOOT)

fig3_path = os.path.join(OUT_DIR, "fig3_framework_chord_bridges.png")
fig.savefig(fig3_path, dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 4: Quantitative Biophysical Boundaries & Four Kinetic Clocks (Unified Style)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
fig.subplots_adjust(hspace=0.40, wspace=0.28, left=0.14, right=0.96, top=0.87, bottom=0.09)

fig.text(0.04, 0.955, "4  Biophysical boundaries and quantitative feasibility yardstick",
         fontsize=15.0, fontweight="bold", color=COL_TITLE)
fig.text(0.04, 0.922, "Verified PULSE protoplast benchmark (Ref. 5) paired with dimensionless optical-attenuation and four-clock ODE models (03_opto_fruit_calculator.py)",
         fontsize=9.8, color=COL_SUB)

# Panel a: PULSE verified benchmark
ax = axes[0, 0]
bars = ax.bar(["Activation only\n(ROn)", "PULSE\n(PhyB + EL222)"], [33.1, 0.40],
              color=["#7C8D9E", FAM_COLORS["O"]], width=0.46)
for b, v in zip(bars, [33.1, 0.40]):
    ax.text(b.get_x() + b.get_width()/2, v + 1.1, f"{v:.2f}%" if v < 1 else f"{v:.1f}%",
            ha="center", va="bottom", fontweight="bold", fontsize=9.2, color=COL_TITLE)
ax.annotate("~83-fold lower\nrelative leakage\n(n = 6 protoplasts)",
            xy=(1, 3.8), xytext=(0.45, 20),
            arrowprops=dict(arrowstyle="->", color=FAM_COLORS["O"], lw=1.4),
            fontsize=8.2, color=COL_TITLE,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F7FC", edgecolor=FAM_COLORS["O"], lw=0.8))
ax.set_ylim(0, 42)
ax.set_ylabel("White-mix / red-light output (%)")
ax.set_title("a   Ambient-light discrimination (Ref. 5)", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=8)
ax.grid(axis="y", linestyle=":", color="#E2E8F0")
ax.set_axisbelow(True)

# Panel b: Dimensionless optical attenuation & lateral blur
ax = axes[0, 1]
x_s = np.linspace(-4, 4, 401)
for z_l, col, ls, lbl in [
    (0.0, COL_TITLE, "-", "Surface (z/\u2113 = 0): A = 0.74"),
    (1.0, FAM_COLORS["R"], "--", "Mid-depth (z/\u2113 = 1): A = 0.28"),
    (2.0, FAM_COLORS["Q"], ":", "Deep tissue (z/\u2113 = 2): A = 0.05"),
]:
    I_vals = np.array([0.5 * math.erfc(x / math.sqrt(2.0)) * math.exp(-z_l) for x in x_s])
    A_vals = (I_vals ** 2) / (0.30 ** 2 + I_vals ** 2)
    ax.plot(x_s, A_vals, color=col, linestyle=ls, lw=2.2, label=lbl)
ax.axvline(0, color="#94A3B8", linestyle="-.", lw=1.0)
ax.set_xlabel("Normalized lateral position (x / \u03c3)")
ax.set_ylabel("Normalized Hill response A(x, z)")
ax.set_ylim(-0.04, 1.08)
ax.legend(frameon=False, fontsize=8.2, loc="upper right")
ax.set_title("b   Tissue optical blur & depth decay (model)", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=8)
ax.grid(True, linestyle=":", color="#E2E8F0")

# Panel c: Four Coupled Kinetic Clocks
ax = axes[1, 0]
clocks = [
    ("1. Photochemical\n(switch on/off)", 1e0, 1e3, FAM_COLORS["O"], "sec - min"),
    ("2. Expression\n(mRNA & protein)", 1e3, 1e5, FAM_COLORS["R"], "hours"),
    ("3. Regulatory /\nEpigenetic [82]", 1e4, 1e6, FAM_COLORS["P"], "hrs - days"),
    ("4. Fruit quality\n& shelf life", 1e5, 2e6, FAM_COLORS["Q"], "days - wks"),
]
y_c = np.arange(len(clocks))[::-1]
for y, (lbl, tmin, tmax, col, stxt) in zip(y_c, clocks):
    ax.barh(y, tmax - tmin, left=tmin, height=0.52, color=col, alpha=0.90)
    ax.text(tmax * 1.3, y, stxt, va="center", fontsize=8.2, fontweight="bold", color=col)
ax.set_xscale("log")
ax.set_xlim(0.5, 3e7)
ax.set_yticks(y_c)
ax.set_yticklabels([c[0] for c in clocks], fontsize=8.2)
ax.set_xlabel("Characteristic timescale (seconds, log scale)")
ax.set_title("c   Four coupled clocks after light-off", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=8)
ax.grid(axis="x", linestyle=":", color="#E2E8F0")
ax.set_axisbelow(True)

# Panel d: Reversible vs Bistable Pulse-Memory ODE
ax = axes[1, 1]
t_grid = np.linspace(0, 12, 1201)
dt = t_grid[1] - t_grid[0]
def solve_clock(kf):
    r = 0.01
    out = [r]
    for t in t_grid[:-1]:
        def f(tt, rr):
            uu = 1.0 if tt <= 2.0 else 0.0
            return 0.6 * uu + kf * (rr * rr) / (0.16 + rr * rr) - 1.0 * rr
        k1 = f(t, r)
        k2 = f(t + 0.5*dt, r + 0.5*dt*k1)
        k3 = f(t + 0.5*dt, r + 0.5*dt*k2)
        k4 = f(t + dt, r + dt*k3)
        r = max(0.0, r + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4))
        out.append(r)
    return np.array(out)

ax.axvspan(0, 2.0, color="#F7F4EC", alpha=0.95, label="Light pulse ON (u = 1)")
ax.plot(t_grid, solve_clock(0.0), color="#7C8D9E", lw=2.2, ls="--", label="Reversible (k_f = 0 -> 0.00)")
ax.plot(t_grid, solve_clock(1.2), color=FAM_COLORS["Q"], lw=2.3, label="Pulse memory (k_f = 1.2 -> 1.05)")
ax.set_xlabel("Dimensionless time after illumination onset")
ax.set_ylabel("Regulatory state r(t)")
ax.set_ylim(-0.05, 1.48)
ax.legend(frameon=False, fontsize=8.2, loc="upper right")
ax.set_title("d   Reversible control vs. pulse memory (ODE)", loc="left", fontsize=10.5, fontweight="bold", color=COL_TITLE, pad=8)
ax.grid(True, linestyle=":", color="#E2E8F0")

fig.text(0.04, 0.015,
         "Panel a reproduces published protoplast means (Ochoa-Fernandez et al. 2020 [5]); panels b and d are dimensionless models assigning no physical fruit length or day-scale shelf life.",
         fontsize=7.6, color=COL_FOOT)

fig4_path = os.path.join(OUT_DIR, "fig4_framework_biophysical_boundaries.png")
fig.savefig(fig4_path, dpi=300)
plt.close(fig)

for p in [fig1_path, fig2_path, fig3_path, fig4_path]:
    print("Generated:", os.path.abspath(p))

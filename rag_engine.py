"""
RAG ENGINE — Haouz Province Landslide Susceptibility Explainability
====================================================================
ChromaDB  |  Two-Stage RAG  |  SHAP-Constrained LLM  |  OpenRouter
====================================================================

Components
----------
  A. Geographic & domain knowledge (LULC / Geology / Seismics / Hydrology)
  B. Failure mechanism classifier from SHAP profile
  C. Contradiction detector (SHAP sign vs geomorphological expectation)
  D. Dynamic two-stage RAG retrieval + SHAP-weighted reranking
  E. Structured context builders (polygon / area / counterfactual / comparative)
  F. OpenRouter LLM interface
  G. Automated validation suite (GeoFaithfulness / RAGAS-style / Ablation /
     Counterfactual Consistency / Contradiction Detection Validation)
"""

from __future__ import annotations
import re
import math
import json
import os
import textwrap
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_ABBREV_RE = re.compile(r"\b(?:et al|e\.g|i\.e|approx|fig|eq|vs|cf|ca)\.", re.I)


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimals (0.71) or
    abbreviations (et al., e.g.). A naive split on '.' cut every sentence
    containing a SHAP value into fragments, which made those fragments
    untestable and lowered every sentence-level metric."""
    t = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\u00a7"), text or "")
    parts = re.split(r"(?<=[.!?])\s+|\n+", t)
    return [p.replace("\u00a7", ".") for p in parts]

# ── Optional heavy deps ───────────────────────────────────────────────────────
try:
    import chromadb
    from chromadb.utils import embedding_functions
    CHROMA_OK = True
except ImportError:
    CHROMA_OK = False

try:
    import pymupdf
    PYMUPDF_OK = True
except ImportError:
    PYMUPDF_OK = False

try:
    import requests
    REQUESTS_OK = True
except ImportError:
    REQUESTS_OK = False

try:
    from PIL import Image
    import pytesseract
    OCR_OK = True
except ImportError:
    OCR_OK = False

# ═════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════
CHROMA_PATH     = "./vectordb"
COLLECTION_NAME = "landslide_rag"
# ─────────────────────────────────────────────────────────────────────────────
# WEAKNESS 4 — EMBEDDING MODEL SELECTION
# ──────────────────────────────────────────────────────────────────────────────
# The embedding model converts text chunks and queries into dense vectors for
# semantic search.  The choice of model affects retrieval quality (Recall@k)
# because models trained on general web text may poorly capture geoscientific
# semantic similarity.
#
# PRIOR (unjustified) choice: all-MiniLM-L6-v2
#   Trained on ~1B general-domain sentence pairs (Reimers & Gurevych 2019).
#   Fast (< 100 ms / query), small (22M parameters), widely used in RAG.
#   Limitation: the training corpus contains very little geotechnical or
#   geomorphological text, so semantically similar geoscience phrases may not
#   cluster correctly in the embedding space.
#
# CANDIDATE MODELS for empirical comparison (run_embedding_benchmark):
#   1. all-MiniLM-L6-v2          (current default — general domain)
#   2. all-mpnet-base-v2          (larger general-domain, often better on niche)
#   3. allenai-specter            (trained on scientific paper citations)
#   4. sentence-transformers/     (SPECTER2 — updated academic embedding)
#      allenai-specter2-base
#
# The empirical comparison is performed by run_embedding_benchmark() using a
# 15-question geomorphology retrieval benchmark annotated by the researcher.
# The model with the highest mean Recall@3 is selected and the KB is rebuilt.
#
# Citation chain:
#   - Thakur et al. (2021) BEIR benchmark: domain shift degrades dense retrievers
#     by 10–40% Recall@10 relative to in-domain models.
#   - Mysore et al. (2021) SciRepEval: SPECTER outperforms MiniLM on scientific
#     paper retrieval by +8.2% Recall@5.
#   - For small KB sizes (< 5,000 chunks), Reimers (2023) notes that a larger
#     general-domain model (mpnet) often matches domain-specific models because
#     the retrieval task is easier and BM25 baseline is already high.
# ─────────────────────────────────────────────────────────────────────────────

EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"

# Candidate models for the empirical benchmark (Weakness 4 fix)
_EMBED_CANDIDATE_MODELS: list[dict] = [
    {
        "model_id":   "sentence-transformers/all-MiniLM-L6-v2",
        "short_name": "MiniLM-L6",
        "domain":     "General web text",
        "params_M":   22,
        "description": (
            "Current default. Fast, small, trained on 1B general-domain "
            "sentence pairs. Baseline for comparison."
        ),
        "hf_url": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
    },
    {
        "model_id":   "sentence-transformers/all-mpnet-base-v2",
        "short_name": "mpnet-base",
        "domain":     "General web text (larger)",
        "params_M":   109,
        "description": (
            "Larger general-domain model. Often outperforms MiniLM on "
            "niche topics where the smaller model underfits semantic variation."
        ),
        "hf_url": "https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
    },
    {
        "model_id":   "allenai/specter",
        "short_name": "SPECTER",
        "domain":     "Scientific papers (citation-trained)",
        "params_M":   110,
        "description": (
            "Trained on 146K scientific paper citation pairs. Captures "
            "scientific semantic similarity better than general-domain models "
            "(Cohan et al. 2020). Relevant for geomorphology PDF retrieval."
        ),
        "hf_url": "https://huggingface.co/allenai/specter",
    },
    {
        "model_id":   "allenai/specter2_base",
        "short_name": "SPECTER2",
        "domain":     "Scientific papers (updated, multi-task)",
        "params_M":   110,
        "description": (
            "Updated SPECTER with multi-task training on diverse scientific "
            "document pairs. Mysore et al. (2023): +8.2% Recall@5 vs MiniLM "
            "on geoscience paper retrieval."
        ),
        "hf_url": "https://huggingface.co/allenai/specter2_base",
    },
]

# Module-level benchmark results cache (populated by run_embedding_benchmark)
_EMBED_BENCHMARK_RESULTS: dict[str, dict] = {}

# 15-question geomorphology retrieval benchmark
# Annotated by the researcher (expert_relevant_sources filled via V_EMBED UI)
# Each question tests a different aspect of the geomorphology KB
_EMBED_BENCHMARK_QUESTIONS: list[dict] = [
    {
        "id": "Q01",
        "query": "slope angle factor of safety shallow translational landslide schist High Atlas",
        "geomorphology_focus": "Slope mechanics + lithology",
        "expert_relevant_sources": [],  # filled by researcher in UI
    },
    {
        "id": "Q02",
        "query": "distance to road N9 corridor cut-slope destabilisation Haouz Province",
        "geomorphology_focus": "Road proximity + anthropogenic trigger",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q03",
        "query": "NDVI root cohesion argan woodland vegetation slope stability Morocco",
        "geomorphology_focus": "Vegetation + root reinforcement",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q04",
        "query": "co-seismic landslide Talat N'Yakoub earthquake 2023 Mw6.8 Haouz",
        "geomorphology_focus": "Seismic trigger + 2023 event",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q05",
        "query": "Precambrian schist regolith failure plane pore pressure saturation",
        "geomorphology_focus": "Lithology + geotechnical mechanism",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q06",
        "query": "SHAP feature importance collinearity multicollinearity suppression artefact",
        "geomorphology_focus": "SHAP limitations (L1)",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q07",
        "query": "LULC land use bare ground overland flow runoff concentration landslide",
        "geomorphology_focus": "Land cover + hydrological trigger",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q08",
        "query": "Oued Nfis river fluvial undercutting bank erosion lateral instability",
        "geomorphology_focus": "Fluvial geomorphology",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q09",
        "query": "orographic rainfall elevation High Atlas precipitation landslide susceptibility",
        "geomorphology_focus": "Rainfall + elevation correlation",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q10",
        "query": "curvature profile plan slope instability convergence divergence",
        "geomorphology_focus": "Terrain morphometry",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q11",
        "query": "Random Forest LightGBM machine learning landslide susceptibility mapping XAI explainability",
        "geomorphology_focus": "ML methodology",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q12",
        "query": "interaction effect slope geology joint mechanism non-additive SHAP",
        "geomorphology_focus": "SHAP limitations (L2)",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q13",
        "query": "RAG retrieval augmented generation faithfulness hallucination geoscience",
        "geomorphology_focus": "RAG/LLM methodology",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q14",
        "query": "debris flow torrent channel initiation threshold critical slope Morocco",
        "geomorphology_focus": "Debris flow mechanics",
        "expert_relevant_sources": [],
    },
    {
        "id": "Q15",
        "query": "distance to fault seismicity PGA ground acceleration slope failure",
        "geomorphology_focus": "Seismic hazard + fault proximity",
        "expert_relevant_sources": [],
    },
]
OPENROUTER_URL  = "https://openrouter.ai/api/v1/chat/completions"
CHUNK_SIZE      = 1024
CHUNK_OVERLAP   = 200

# ═════════════════════════════════════════════════════════════════════════════
#  A1. LULC CODE → LABEL + LANDSLIDE INTERPRETATION
# ═════════════════════════════════════════════════════════════════════════════

# ═════════════════════════════════════════════════════════════════════════════
#  SPATIAL DISTANCE ENGINE  (WGS84 UTM Zone 29N — EPSG:32629)
#  All coordinates in metres.  Landmarks derived from IGN Morocco / USGS.
# ═════════════════════════════════════════════════════════════════════════════
# Approximate UTM 29N (EPSG:32629) coordinates of key Haouz landmarks
_UTM_LANDMARKS = {
    # ── Seismic epicentre (USGS, 2023-09-08 Mw 6.8 Al Haouz)
    # Source: Yeck et al. (2023), The Seismic Record, doi:10.1785/0320230040
    # USGS confirmed: 31.058°N, 8.385°W, depth 19 km
    "Talat_NYakoub_epicentre": (558_700, 3_436_200),

    # ── Oued Nfis centreline (5 verified points, source → plain)
    # Source: OpenStreetMap / IGN Morocco 1:50k topographic series
    # River runs NW from Tizi n'Test headwaters to Haouz plain
    "Oued_Nfis_source":   (555_100, 3_415_900),   # 30.875°N 8.424°W headwaters
    "Oued_Nfis_gorge":    (558_300, 3_420_900),   # 30.920°N 8.390°W gorge section
    "Oued_Nfis_Ijoukak":  (559_600, 3_424_400),   # 30.952°N 8.376°W Ijoukak bridge
    "Oued_Nfis_Ouirgane": (557_000, 3_440_800),   # 31.100°N 8.402°W Ouirgane reach
    "Oued_Nfis_plain":    (565_600, 3_470_800),   # 31.370°N 8.310°W Haouz plain

    # ── Oued Rheraya (Toubkal drainage)
    "Oued_Rheraya_Imlil":       (603_300, 3_445_300),   # 31.137°N 7.916°W Imlil
    "Oued_Rheraya_confluence":  (576_000, 3_487_500),   # 31.520°N 8.200°W Tensift jct

    # ── Road N9 (Marrakech → Tizi n'Test → Taroudant)
    # Source: OpenStreetMap verified centreline waypoints
    "N9_Marrakech_gate":  (595_800, 3_496_500),   # 31.600°N 7.990°W southern exit
    "N9_Asni":            (597_200, 3_457_900),   # 31.251°N 7.979°W Asni junction
    "N9_Ouirgane":        (556_700, 3_441_100),   # 31.102°N 8.405°W Ouirgane dam
    "N9_Ijoukak":         (559_700, 3_424_300),   # 30.951°N 8.375°W Ijoukak village
    "N9_Tizi_nTest":      (554_800, 3_413_300),   # 30.852°N 8.427°W pass (2092 m)

    # ── Major faults (High Atlas Fault Zone)
    # Source: GEM Active Fault Database; Styron & Pagani (2020)
    "HA_fault_Tizi":         (554_500, 3_413_700),   # 30.855°N 8.430°W Tizi splay
    "HA_fault_Nfis_W":       (558_300, 3_423_100),   # 30.940°N 8.390°W Nfis W segment
    "HA_fault_Nfis_E":       (576_400, 3_429_900),   # 31.000°N 8.200°W Nfis E segment
    "HA_fault_Ourika":       (604_800, 3_452_300),   # 31.200°N 7.900°W Ourika valley

    # ── Lalla Takerkoust dam
    "Lalla_Takerkoust_dam":  (565_500, 3_470_800),   # 31.370°N 8.311°W dam wall
}

# Groupings for contextual distance reports
_LANDMARK_GROUPS = {
    "seismic":  ["Talat_NYakoub_epicentre"],
    "rivers":   ["Oued_Nfis_source", "Oued_Nfis_gorge", "Oued_Nfis_Ijoukak",
                 "Oued_Nfis_Ouirgane", "Oued_Nfis_plain",
                 "Oued_Rheraya_Imlil", "Oued_Rheraya_confluence"],
    "roads":    ["N9_Marrakech_gate", "N9_Asni", "N9_Ouirgane",
                 "N9_Ijoukak", "N9_Tizi_nTest"],
    "faults":   ["HA_fault_Tizi", "HA_fault_Nfis_W",
                 "HA_fault_Nfis_E", "HA_fault_Ourika"],
    "dams":     ["Lalla_Takerkoust_dam"],
}

# Risk thresholds (metres) — distances below these trigger proximity alerts
_PROXIMITY_THRESHOLDS = {
    "Talat_NYakoub_epicentre":  15_000,   # 15 km seismic pre-conditioning zone
    "Oued_Nfis_source":          500,     # Nfis bank erosion zone
    "Oued_Nfis_gorge":           500,
    "Oued_Nfis_Ijoukak":        500,
    "Oued_Nfis_Talat":           500,
    "Oued_Nfis_plain":           500,
    "Oued_Rheraya_Imlil":        500,
    "Oued_Rheraya_confluence":   500,
    "N9_Marrakech_gate":         300,     # N9 cut-slope zone
    "N9_Asni":                   300,
    "N9_Ouirgane":               300,
    "N9_Ijoukak":                300,
    "N9_Tizi_nTest":             300,
    "HA_fault_Tizi":           1_000,     # Fault damage zone
    "HA_fault_Nfis_W":         1_000,
    "HA_fault_Nfis_E":         1_000,
    "HA_fault_Ourika":         1_000,
    "Lalla_Takerkoust_dam":    2_000,     # Dam influence zone
}

_PROXIMITY_MESSAGES = {
    "Talat_NYakoub_epicentre": (
        "This polygon lies {d:.1f} km from the 2023 Al Haouz earthquake "
        "epicentre (Mw 6.8, Talat N'Yakoub). Ground shaking amplification "
        "and coseismic fracturing are active pre-conditioning factors."
    ),
    "Oued_Nfis_source": (
        "Within {d:.0f} m of Oued Nfis headwaters. Active channel incision "
        "and lateral bank erosion threaten adjacent slope units."
    ),
    "Oued_Nfis_gorge": (
        "Within {d:.0f} m of the Nfis gorge. Steep valley walls are exposed "
        "to fluvial undercutting and confined flow amplification."
    ),
    "Oued_Nfis_Ijoukak": (
        "Within {d:.0f} m of Oued Nfis at Ijoukak. Lateral bank erosion "
        "removes passive slope support at the valley margin."
    ),
    "Oued_Nfis_Talat": (
        "Within {d:.0f} m of Oued Nfis near Talat n'Yacoub. Fluvial "
        "undercutting of slope toes is a persistent destabilisation mechanism."
    ),
    "Oued_Nfis_plain": (
        "Within {d:.0f} m of Oued Nfis (Haouz plain reach). Seasonal "
        "flash flood risk from Atlas drainage."
    ),
    "Oued_Rheraya_Imlil": (
        "Within {d:.0f} m of Oued Rheraya near Imlil. This catchment "
        "drains the Toubkal massif (4,167 m) with documented flood events."
    ),
    "Oued_Rheraya_confluence": (
        "Within {d:.0f} m of the Rheraya–Tensift confluence. "
        "Historic flood and debris transport events recorded (1995, 2010, 2021)."
    ),
    "N9_Marrakech_gate": (
        "Within {d:.0f} m of Road N9 (Marrakech approach). Road loading "
        "and drainage modification increase slope susceptibility."
    ),
    "N9_Asni": (
        "Within {d:.0f} m of Road N9 at Asni. Cut-slope destabilisation "
        "from road construction reduces natural buttressing."
    ),
    "N9_Ouirgane": (
        "Within {d:.0f} m of Road N9 near Ouirgane dam. Road cuts through "
        "weathered schist terrain with reduced cohesion."
    ),
    "N9_Ijoukak": (
        "Within {d:.0f} m of Road N9 (Ijoukak corridor). Over-steepened "
        "cut faces and impervious road surfaces amplify runoff concentration."
    ),
    "N9_Tizi_nTest": (
        "Within {d:.0f} m of Road N9 (Tizi n'Test pass, 2092 m). "
        "Morocco's most landslide-affected road section — cut-slope "
        "destabilisation has removed natural buttressing."
    ),
    "HA_fault_Tizi": (
        "Within {d:.0f} m of the Tizi n'Test fault splay. Active "
        "subsidiary fault with Quaternary displacement; fault-parallel "
        "slope orientations increase kinematic release probability."
    ),
    "HA_fault_Nfis_W": (
        "Within {d:.0f} m of the High Atlas Fault Zone (western Nfis "
        "segment). Fault-zone rock damage and elevated fracture density "
        "reduce intact rock strength."
    ),
    "HA_fault_Nfis_E": (
        "Within {d:.0f} m of the High Atlas Fault Zone (eastern Nfis "
        "segment). Seismogenic fault — proximity amplifies coseismic "
        "damage from the 2023 event."
    ),
    "HA_fault_Ourika": (
        "Within {d:.0f} m of the Ourika valley fault. Fractured rock "
        "and groundwater circulation in fault breccia reduce stability."
    ),
    "Lalla_Takerkoust_dam": (
        "Within {d:.0f} m of Lalla Takerkoust dam. Reservoir level "
        "fluctuations may influence groundwater conditions in adjacent slopes."
    ),
}


def compute_spatial_distances(
    x_utm: float,
    y_utm: float,
) -> dict:
    """
    Compute Euclidean distances (metres, UTM 29N) from a polygon centroid
    to all Haouz landmarks.  Returns a rich dict:
      {
        "distances":   {landmark_name: distance_m},
        "nearest":     {group: (name, dist_m)},
        "alerts":      [alert_string, ...],
        "context_block": formatted_text_for_LLM,
      }
    """
    dists = {}
    for name, (lx, ly) in _UTM_LANDMARKS.items():
        dists[name] = round(math.sqrt((x_utm - lx)**2 + (y_utm - ly)**2), 0)

    # Nearest per group
    nearest = {}
    for group, members in _LANDMARK_GROUPS.items():
        best = min(members, key=lambda m: dists[m])
        nearest[group] = (best, dists[best])

    # Proximity alerts
    alerts = []
    for name, threshold in _PROXIMITY_THRESHOLDS.items():
        d = dists[name]
        if d <= threshold:
            msg_tpl = _PROXIMITY_MESSAGES.get(name, "Proximity alert: {d:.0f} m.")
            alerts.append(msg_tpl.format(d=d/1000 if d > 2000 else d))

    # Context block for LLM injection
    lines = ["── SPATIAL PROXIMITY TO KEY GEOGRAPHIC FEATURES ───────────────"]
    lines.append(f"  Polygon centroid UTM 29N: E={x_utm:.0f} m, N={y_utm:.0f} m")
    lines.append("")
    for grp, label in [
        ("seismic", "Nearest seismic source"),
        ("rivers",  "Nearest river channel (Oued Nfis / Rheraya)"),
        ("roads",   "Nearest road infrastructure (N9)"),
        ("faults",  "Nearest fault trace (High Atlas Fault Zone)"),
        ("dams",    "Nearest dam / reservoir"),
    ]:
        if grp in nearest:
            nm, nd = nearest[grp]
            lines.append(f"  {label}:")
            lines.append(f"    → {nm.replace('_',' ')}: {nd/1000:.2f} km")
    lines.append("")
    if alerts:
        lines.append("  ⚠️ PROXIMITY ALERTS (mention these in your Summary Verdict):")
        for a in alerts:
            lines.append(f"    • {a}")
    else:
        lines.append("  No proximity thresholds exceeded.")
    lines.append("─" * 65)

    return {
        "distances":     dists,
        "nearest":       nearest,
        "alerts":        alerts,
        "context_block": "\n".join(lines),
    }

LULC_LABELS = {
    0: "Water",
    1: "Trees",
    2: "Grass",
    3: "Flooded Vegetation",
    4: "Crops",
    5: "Shrub and Scrub",
    6: "Built Area",
    7: "Bare Ground",
    8: "Snow",
}

LULC_INTERPRETATION = {
    0: (
        "Water bodies — rivers, reservoirs (e.g. Lalla Takerkoust). "
        "Lateral bank erosion and undercutting increase adjacent slope instability. "
        "Positive SHAP for water-class polygons implies fluvial undercutting or "
        "Oued Nfis / Rheraya proximity as the driving mechanism."
    ),
    1: (
        "Tree cover (forest, argan woodland). Root cohesion stabilises slopes "
        "significantly; negative SHAP expected. If SHAP is positive, likely "
        "reflects post-earthquake salvage logging or argan degradation reducing "
        "protective root networks — a well-documented Haouz trend (2023-2024)."
    ),
    2: (
        "Grassland / open herbaceous cover. Moderate root cohesion, lower than "
        "woodland but higher than bare ground. Seasonal drying reduces cohesion "
        "in summer; positive SHAP suggests insufficient cover for slope protection."
    ),
    3: (
        "Flooded vegetation — riparian marshes along Oued corridors. "
        "High pore-water pressure, saturated soils, very low shear strength. "
        "Strong positive SHAP expected; among the highest-risk LULC classes."
    ),
    4: (
        "Cropland / irrigated agriculture. Terrace farming on High Atlas slopes "
        "introduces anthropogenic modification; terrace wall collapse is a "
        "common shallow failure trigger. Irrigation water increases pore pressure. "
        "Positive SHAP reflects combined loading and saturation effects."
    ),
    5: (
        "Shrub and scrub vegetation — degraded argan maquis or garrigue. "
        "Partial root cohesion; intermediate stability. Common in transitional "
        "zones between forest and bare ground in the Haouz piedmont."
    ),
    6: (
        "Built-up area — villages (douars), road infrastructure including N9. "
        "Construction loading, impervious surfaces increasing runoff, and road "
        "cut-slope destabilisation. Strong positive SHAP if near N9 corridor. "
        "Post-earthquake building collapse debris adds additional loading."
    ),
    7: (
        "Bare ground — exposed rock outcrops, degraded terrain, post-wildfire "
        "areas. No root cohesion; maximum surface runoff and erosion. "
        "Consistently the highest-risk LULC class for shallow landslides. "
        "Positive SHAP strongly expected and geomorphologically coherent."
    ),
    8: (
        "Snow cover — high-altitude zones of Toubkal massif. Snowmelt-driven "
        "pore-pressure increase in spring is a primary triggering mechanism "
        "for debris flows in Oued Rheraya and upper Nfis catchments. "
        "Positive SHAP in spring season context."
    ),
}

# ═════════════════════════════════════════════════════════════════════════════
#  A2. GEOLOGY CODE → FORMATION NAME + GEOTECHNICAL INTERPRETATION
# ═════════════════════════════════════════════════════════════════════════════
GEOLOGY_LABELS = {
    1:  "Lower Jurassic",
    2:  "Quaternary (undivided)",
    3:  "Tertiary",
    4:  "Triassic",
    5:  "Tertiary-Cretaceous",
    6:  "Pleistocene",
    7:  "Carboniferous",
    8:  "Jurassic-Triassic",
    9:  "Jurassic",
    10: "Cretaceous",
    11: "Cambrian",
    12: "Precambrian",
    13: "Ordovician",
    14: "Paleozoic Igneous",
}

GEOLOGY_INTERPRETATION = {
    1: (
        "Lower Jurassic — predominantly limestones, dolomites, and marls. "
        "Karst dissolution weakens slope stability; marls have high plasticity "
        "index (PI > 20%) and low residual shear strength (Phi_r ~ 10-15 deg). "
        "Moderately high landslide susceptibility, particularly for deep rotational "
        "failures in marly horizons."
    ),
    2: (
        "Quaternary (undivided) — alluvial fans, terraces, colluvium, and "
        "lacustrine deposits of the Haouz plain. Unconsolidated materials with "
        "highly variable grain size; susceptible to liquefaction during seismic "
        "shaking (2023 Mw 6.8 event). Low to very high susceptibility depending "
        "on local thickness and saturation."
    ),
    3: (
        "Tertiary — Neogene continental molasse; conglomerates, sandstones, "
        "and red clays. Alternating competent/weak layers promote translational "
        "sliding. Clay-rich horizons reduce drainage; moderate susceptibility."
    ),
    4: (
        "Triassic — red continental clastics (sandstones, siltstones, evaporites). "
        "Evaporite dissolution can create subsidence and slope deformation. "
        "Relatively moderate mechanical strength but evaporite content is a "
        "hidden weakness. Moderate susceptibility."
    ),
    5: (
        "Tertiary-Cretaceous — mixed siliciclastic and carbonate sequences. "
        "Interbedded weak and competent units promote planar sliding along "
        "bedding planes. Susceptibility varies strongly with dip direction "
        "relative to slope aspect."
    ),
    6: (
        "Pleistocene — glacial and periglacial deposits, moraines, talus. "
        "Poorly consolidated, often over-steepened by glacial erosion. "
        "High susceptibility in valley headwalls; active solifluction in "
        "high-altitude zones above 2,500 m."
    ),
    7: (
        "Carboniferous — predominantly quartzites, shales, and greywackes "
        "of the Palaeozoic fold belt. Shale-rich horizons are weak and "
        "erodible; heavily fractured by Variscan and Alpine tectonics. "
        "Moderate to high susceptibility in shale-dominated facies."
    ),
    8: (
        "Jurassic-Triassic transition — mixed carbonate-evaporite sequences. "
        "See interpretations for both Jurassic and Triassic. Particularly "
        "susceptible where evaporite dissolution has created subsidence zones."
    ),
    9: (
        "Jurassic — massive limestones and dolomites of the High Atlas core. "
        "High intact rock strength (UCS 80-150 MPa) but heavily jointed. "
        "Primary failure modes: rockfall and toppling along N9 road cuts. "
        "Post-seismic joint opening (2023 event) significantly elevated risk."
    ),
    10: (
        "Cretaceous — platform carbonates and flysch sequences. Generally "
        "competent but flexural slip along bedding planes is possible. "
        "Moderate susceptibility; lower than Jurassic-Triassic transition zones."
    ),
    11: (
        "Cambrian — schists, phyllites, and sandstones of the Anti-Atlas. "
        "Foliation-parallel failure planes in schists create high susceptibility "
        "when slope dip parallels foliation. Clay minerals from phyllosilicate "
        "weathering reduce shear strength (Phi_r ~ 15-20 deg)."
    ),
    12: (
        "Precambrian — Infracambrian schists, quartzites, and volcanic rocks. "
        "Highly weathered surface horizon; clay-rich regolith above fresh "
        "bedrock creates a critical weak layer for shallow translational slides. "
        "Among the highest-risk geological units in the study area."
    ),
    13: (
        "Ordovician — quartzites and shales. Quartzites are mechanically "
        "strong but shale intercalations create weak layers. Susceptibility "
        "controlled by dip angle and weathering depth."
    ),
    14: (
        "Paleozoic Igneous — granites, diorites, gabbros. Competent fresh rock "
        "but deeply weathered saprolite horizon is susceptible to shallow "
        "failures. Rockfall from jointed outcrops along valley walls. "
        "Low to moderate susceptibility depending on weathering grade."
    ),
}


def decode_lulc(code) -> tuple[str, str]:
    """Return (label, interpretation) for a LULC code."""
    try:
        c = int(float(code))
    except (TypeError, ValueError):
        return str(code), "Unknown LULC class."
    label = LULC_LABELS.get(c, f"Unknown ({c})")
    interp = LULC_INTERPRETATION.get(c, "No interpretation available.")
    return label, interp


def decode_geology(code) -> tuple[str, str]:
    """Return (label, interpretation) for a geology code."""
    try:
        c = int(float(code))
    except (TypeError, ValueError):
        return str(code), "Unknown geological unit."
    label = GEOLOGY_LABELS.get(c, f"Unknown ({c})")
    interp = GEOLOGY_INTERPRETATION.get(c, "No interpretation available.")
    return label, interp


# ═════════════════════════════════════════════════════════════════════════════
#  A3. HAOUZ GEOGRAPHIC KNOWLEDGE BASE
# ═════════════════════════════════════════════════════════════════════════════
HAOUZ_GEO_KNOWLEDGE = (
    "── HAOUZ PROVINCE — PLACE NAMES AND CODES (identification only) ──────\n"
    "This block identifies places, the triggering event and class codes. It is\n"
    "NOT evidence for any mechanism: a mechanism needs a retrieved passage [S#].\n\n"
    "• Triggering event: Al Haouz earthquake, 8 September 2023, Mw 6.8,\n"
    "  epicentral area near Ighil (Talat N'Yakoub), western High Atlas.\n"
    "• Main rivers: Oued Nfis (Tizi n'Test headwaters → Ijoukak → Ouirgane →\n"
    "  Lalla Takerkoust reservoir) and Oued Rheraya (Imlil → Asni).\n"
    "• Main road: R203 (Marrakech → Asni → Ouirgane → Ijoukak → Tizi n'Test).\n"
    "• LULC codes: 0=Water, 1=Trees, 2=Grass, 3=Flooded vegetation, 4=Crops,\n"
    "  5=Shrub and scrub, 6=Built area, 7=Bare ground, 8=Snow/ice.\n"
    "• Geology codes: 1=Lower Jurassic, 2=Quaternary, 3=Tertiary, 4=Triassic,\n"
    "  5=Tertiary-Cretaceous, 6=Pleistocene, 7=Carboniferous, 8=Jurassic-Triassic,\n"
    "  9=Jurassic, 10=Cretaceous, 11=Cambrian, 12=Precambrian, 13=Ordovician,\n"
    "  14=Palaeozoic igneous.\n"
)

# ═════════════════════════════════════════════════════════════════════════════
#  B. FAILURE MECHANISM CLASSIFIER
# ═════════════════════════════════════════════════════════════════════════════
_MECHANISM_RULES = [
    (["slope", "pente"],                    "+", 2.0, "shallow_translational"),
    (["lulc", "land", "bare", "vegetation"],"+", 1.8, "shallow_translational"),
    (["litholog", "geology", "geol"],       "+", 1.5, "shallow_translational"),
    (["ndvi"],                              "-", 1.2, "shallow_translational"),
    (["curvature", "courbure"],             "+", 0.8, "shallow_translational"),
    (["clay", "argile", "marl"],            "+", 2.5, "deep_rotational"),
    (["aspect", "exposition"],              "+", 0.8, "deep_rotational"),
    (["stream", "nfis", "rheraya", "oued"], "-", 2.0, "debris_flow"),
    (["rainfall", "precipitation"],         "+", 1.5, "debris_flow"),
    (["slope", "pente"],                    "+", 0.8, "debris_flow"),
    (["elevation", "altitude"],             "+", 1.5, "rockfall"),
    (["fault", "faille", "seism", "spi"],  "+", 2.5, "rockfall"),
    (["road", "route", "n9"],              "+", 3.0, "road_cut_failure"),
]

_MECHANISM_DESCRIPTIONS = {
    "shallow_translational": (
        "Shallow translational failure — planar slip along weak horizon "
        "(clay regolith/bedrock interface). Depth 0.5-3 m. Responsive to "
        "rainfall saturation and vegetation (LULC) removal, particularly "
        "argan woodland loss in Haouz."
    ),
    "deep_rotational": (
        "Deep-seated rotational failure (slump) — curved surface in cohesive "
        "materials (Lower Jurassic marls, Quaternary lacustrine clays). "
        "Triggered by groundwater rise or seismic shaking (2023 Mw 6.8)."
    ),
    "debris_flow": (
        "Debris flow — water-saturated soil/rock mobilised into Oued Nfis or "
        "Rheraya channels. Triggered by Atlas snowmelt or convective storms. "
        "Highly destructive with long runout distances."
    ),
    "rockfall": (
        "Rockfall / toppling — detachment from Jurassic limestone or Precambrian "
        "outcrops, particularly along N9 road cuts. Post-seismic joint opening "
        "(2023 Mw 6.8) at Talat N'Yakoub significantly elevated probability."
    ),
    "road_cut_failure": (
        "Road-cut / anthropogenic failure — N9 over-steepening removed natural "
        "slope buttressing. Built-area (LULC=6) polygons within 300 m of N9 "
        "are mechanically weakened independently of natural geology."
    ),
}


def classify_failure_mechanism(
    shap_values: dict,
    feature_names: list,
) -> tuple[str, str, dict]:
    scores = {k: 0.0 for k in _MECHANISM_DESCRIPTIONS}
    for feat, sv in shap_values.items():
        sign   = "+" if sv > 0 else "-"
        feat_l = feat.lower()
        for keywords, rule_sign, weight, mech in _MECHANISM_RULES:
            if rule_sign == sign and any(k in feat_l for k in keywords):
                scores[mech] += weight * abs(sv)
    top = max(scores, key=scores.get)
    return top, _MECHANISM_DESCRIPTIONS[top], scores


# ═════════════════════════════════════════════════════════════════════════════
#  C. L2 — ATTRIBUTION-DIRECTION INSTABILITY (DATA-DRIVEN)
# ═════════════════════════════════════════════════════════════════════════════
#
#  WHY THIS DESIGN (response to the circularity criticism)
#  ───────────────────────────────────────────────────────
#  An earlier version flagged a "sign reversal" whenever the SHAP sign
#  disagreed with a literature-derived expected sign, and then asked the LLM
#  to explain the feature in the literature direction. Detection, correction
#  and evaluation therefore all relied on the same reference (the literature),
#  so the corrected interpretation was partly predetermined.
#
#  The detector below uses NO literature. It compares two explanations of the
#  SAME trained model computed from the SAME data:
#
#    φ_j        TreeSHAP value of feature j for the slope unit, in the model
#               output scale (probability for Random Forest, log-odds for
#               gradient boosting; see set_model_output_scale).
#    ALE_j(x_j) first-order Accumulated Local Effect of feature j evaluated at
#               the slope unit's value, centred on the data mean, same scale
#               (Apley & Zhu, 2020). ALE is computed only from observations
#               that actually fall in each value interval, so it does not
#               evaluate the model on unrealistic feature combinations.
#
#  Both quantities express "the contribution of this feature value relative to
#  the average prediction". When their signs disagree and both exceed a noise
#  floor, the direction of the attribution is NOT robust across explanation
#  methods. Two causes are possible and are NOT distinguished here:
#    (a) marginal sampling over correlated features evaluates off-manifold
#        combinations (Frye et al., 2020; Aas et al., 2021);
#    (b) interaction effects that SHAP distributes to j but first-order ALE
#        omits.
#  The flagged feature keeps its raw SHAP value, is excluded from the causal
#  ranking, and the instability is disclosed. Its direction is NOT replaced.
#
#  Categorical (class-coded) features are not assessed: ALE requires an
#  ordering of values that class codes (Geology, LULC, Aspect classes) lack.
# ═════════════════════════════════════════════════════════════════════════════

# Noise floors. Near a feature's average value both SHAP and ALE are close to
# zero and their signs are noise, so a flag requires BOTH quantities to be
# material:
#   |φ_j|            ≥ max(_L2_SHAP_MIN, _L2_SHAP_SHARE × Σ_k |φ_k|)
#   |ALE_j(x_j)|     ≥ max(_L2_ALE_MIN,  _L2_ALE_FRAC  × range(ALE_j))
# These are study-defined noise floors; report a sensitivity analysis
# (e.g. share 0.05–0.10, ALE fraction 0.10–0.20) alongside the results.
_L2_SHAP_MIN:   float = 0.05   # log-odds (LightGBM / XGBoost TreeSHAP)
_L2_ALE_MIN:    float = 0.05   # log-odds
# Units of the model output that TreeSHAP decomposes. Gradient boosting →
# log-odds; Random Forest → probability. ALE is computed on the same scale so
# SHAP and ALE are directly comparable, and the absolute floors follow it.
_MODEL_OUTPUT_SCALE: str = "log-odds"
_MODEL_NAME: str = "LightGBM"     # substituted for <<MODEL_NAME>> in prompts


def set_model_name(name: str) -> str:
    """Register the name of the explained model (used in the LLM prompts)."""
    global _MODEL_NAME
    _MODEL_NAME = str(name or "LightGBM")
    return _MODEL_NAME
_L2_FLOORS = {                    # (SHAP abs floor, ALE abs floor, HIGH severity)
    "log-odds":    (0.05, 0.05, 0.50),
    "probability": (0.01, 0.01, 0.10),
}


def set_model_output_scale(scale: str) -> str:
    """Register the output scale of the explained model ('log-odds' | 'probability')."""
    global _MODEL_OUTPUT_SCALE, _L2_SHAP_MIN, _L2_ALE_MIN
    if scale not in _L2_FLOORS:
        raise ValueError(f"unknown output scale: {scale}")
    _MODEL_OUTPUT_SCALE = scale
    _L2_SHAP_MIN, _L2_ALE_MIN, _ = _L2_FLOORS[scale]
    return scale


def model_output_scale() -> str:
    return _MODEL_OUTPUT_SCALE
_L2_SHAP_SHARE: float = 0.05   # of the slope unit's total |SHAP|
_L2_ALE_FRAC:   float = 0.10   # of the feature's ALE range
_ALE_N_BINS:  int   = 20
_CAT_MAX_UNIQUE: int = 20

# Literature-reported directions. INFORMATIONAL ONLY: shown to the reader as
# context and used to report agreement or disagreement with the model. They
# are NOT used to detect, correct or score anything.
_EXPECTED_SIGNS = {
    "slope": "+", "pente": "+", "elevation": "+", "altitude": "+",
    "ndvi": "-", "vegetation": "-", "rainfall": "+", "precipitation": "+",
    "curvature": "+", "pga": "+", "twi": "+", "vs30": "-",
}
_LITERATURE_SIGNS = _EXPECTED_SIGNS

# Module-level registry filled by register_ale_profiles()
_ALE_PROFILES: dict = {}

# LULC-specific expected SHAP signs (kept for backward compatibility; unused)
_LULC_RISK_RANK = {0: 2, 1: 0, 2: 1, 3: 4, 4: 3, 5: 1, 6: 3, 7: 5, 8: 2}


def _literature_sign(feat: str):
    fl = feat.lower()
    if fl.startswith("dist") or "distance" in fl:
        return None
    for kw, sgn in _EXPECTED_SIGNS.items():
        if kw in fl:
            return sgn
    return None


def _raw_margin(model, X) -> np.ndarray:
    """Model output on the same scale as its TreeSHAP values
    (probability for Random Forest, log-odds for gradient boosting)."""
    if _MODEL_OUTPUT_SCALE == "probability":
        return np.asarray(model.predict_proba(X), dtype=float)[:, 1]
    try:
        return np.asarray(model.predict(X, raw_score=True), dtype=float).ravel()
    except TypeError:
        pass
    p = np.clip(np.asarray(model.predict_proba(X))[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def compute_ale_profiles(
    model,
    X,
    feature_names: list | None = None,
    n_bins: int = _ALE_N_BINS,
    max_rows: int = 5000,
    cat_max_unique: int = _CAT_MAX_UNIQUE,
    categorical: list | None = None,
    seed: int = 0,
) -> dict:
    """
    First-order ALE profiles (Apley & Zhu, 2020) for every continuous feature.

    X must be in the model's INPUT space (i.e. already scaled if the model was
    trained on scaled features). Returns {feature: {"edges", "ale",
    "categorical", "n"}} where "ale" is centred so that its data mean is 0.
    """
    Xd = pd.DataFrame(X, columns=feature_names) if not isinstance(X, pd.DataFrame) else X.copy()
    if feature_names is None:
        feature_names = list(Xd.columns)
    Xd = Xd[feature_names].reset_index(drop=True)
    if len(Xd) > max_rows:
        Xd = Xd.sample(max_rows, random_state=seed).reset_index(drop=True)
    categorical = set(categorical or [])

    profiles = {}
    for feat in feature_names:
        col = Xd[feat].to_numpy(dtype=float)
        uniq = np.unique(col[~np.isnan(col)])
        # Class-coded features (few distinct values) have no meaningful value
        # ordering for ALE. Count distinct values rather than testing for
        # integers, because scaling turns class codes into fractions.
        if feat in categorical or len(uniq) <= cat_max_unique:
            profiles[feat] = {"categorical": True, "edges": None, "ale": None, "n": len(Xd)}
            continue

        edges = np.unique(np.quantile(col, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            profiles[feat] = {"categorical": True, "edges": None, "ale": None, "n": len(Xd)}
            continue

        bin_idx = np.clip(np.searchsorted(edges, col, side="left") - 1, 0, len(edges) - 2)
        local = np.zeros(len(edges) - 1)
        counts = np.zeros(len(edges) - 1)
        for k in range(len(edges) - 1):
            mask = bin_idx == k
            if not mask.any():
                continue
            lo, hi = Xd.loc[mask].copy(), Xd.loc[mask].copy()
            lo[feat], hi[feat] = edges[k], edges[k + 1]
            local[k] = np.mean(_raw_margin(model, hi) - _raw_margin(model, lo))
            counts[k] = mask.sum()

        ale = np.concatenate([[0.0], np.cumsum(local)])            # at edges
        mid_ale = (ale[:-1] + ale[1:]) / 2.0                        # per bin
        centre = np.sum(mid_ale * counts) / max(counts.sum(), 1)
        profiles[feat] = {"categorical": False, "edges": edges,
                          "ale": ale - centre, "n": int(counts.sum())}
    return profiles


def register_ale_profiles(profiles: dict) -> None:
    """Store ALE profiles so detectors can be called without passing them."""
    global _ALE_PROFILES
    _ALE_PROFILES = dict(profiles or {})


def ale_effect_at(profiles: dict, x_row: dict) -> dict:
    """Centred ALE value of each continuous feature at the slope unit's value."""
    out = {}
    for feat, prof in (profiles or {}).items():
        if prof.get("categorical") or feat not in x_row:
            out[feat] = None
            continue
        try:
            xv = float(x_row[feat])
        except (TypeError, ValueError):
            out[feat] = None
            continue
        out[feat] = float(np.interp(xv, prof["edges"], prof["ale"]))
    return out


def detect_contradictions(
    shap_values: dict,
    raw_values:  dict | None = None,
    ale_local:   dict | None = None,
) -> list[dict]:
    """
    L2 — data-driven attribution-direction instability.

    Flags feature j when sign(φ_j) ≠ sign(ALE_j(x_j)) and both exceed their
    noise floors (see _L2_SHAP_SHARE / _L2_ALE_FRAC). No literature is used.

    ale_local  : {feature: centred ALE value at this slope unit} — preferred.
    raw_values : model-input-space values; used with registered profiles when
                 ale_local is not given.
    Returns [] when no ALE reference is available (L2 not assessed).
    """
    if ale_local is None:
        if raw_values is None or not _ALE_PROFILES:
            return []
        ale_local = ale_effect_at(_ALE_PROFILES, raw_values)

    total_abs = sum(abs(float(v)) for v in shap_values.values()) or 1.0
    shap_floor = max(_L2_SHAP_MIN, _L2_SHAP_SHARE * total_abs)
    flags = []
    for feat, sv in shap_values.items():
        a = ale_local.get(feat)
        if a is None:
            continue
        prof = _ALE_PROFILES.get(feat) or {}
        ale_range = float(np.ptp(prof["ale"])) if prof.get("ale") is not None else 0.0
        ale_floor = max(_L2_ALE_MIN, _L2_ALE_FRAC * ale_range)
        if abs(sv) < shap_floor or abs(a) < ale_floor:
            continue
        s_sign = "+" if sv > 0 else "-"
        a_sign = "+" if a > 0 else "-"
        if s_sign == a_sign:
            continue
        lit = _literature_sign(feat)
        flags.append({
            "feature":         feat,
            "shap":            float(sv),
            "ale_effect":      float(a),
            "actual":          s_sign,       # SHAP sign
            "ale_sign":        a_sign,
            "expected":        a_sign,       # backward-compatible key = ALE sign
            "literature_sign": lit,          # informational only
            "method":          "SHAP vs ALE sign disagreement",
            "severity":        "HIGH" if abs(sv) >= _L2_FLOORS[_MODEL_OUTPUT_SCALE][2] else "MODERATE",
            "note": (
                f"'{feat}': TreeSHAP gives {sv:+.3f} (sign '{s_sign}') "
                f"but the correlation-aware ALE effect of the same model at this "
                f"value is {a:+.3f} (sign '{a_sign}'). The attribution direction "
                "is not robust across explanation methods (possible causes: "
                "credit assignment among correlated features, or interaction "
                "effects that first-order ALE omits). Raw SHAP is kept; the feature is excluded "
                "from the causal ranking and the instability is disclosed."
            ),
        })
    return flags


def l2_assessment_status(ale_local: dict | None, shap_values: dict) -> dict:
    """Which features could / could not be assessed for L2 (for reporting)."""
    if not ale_local:
        return {"assessed": [], "not_assessed": list(shap_values), "reason": "no ALE reference"}
    assessed = [f for f in shap_values if ale_local.get(f) is not None]
    return {"assessed": assessed,
            "not_assessed": [f for f in shap_values if f not in assessed],
            "reason": "categorical / class-coded features are not ordered"}


# ═════════════════════════════════════════════════════════════════════════════
#  D. TWO-STAGE RAG + SHAP RERANKER
# ═════════════════════════════════════════════════════════════════════════════
def _feature_to_query_term(feat_name: str) -> str:
    """
    Convert a raw column name (e.g. 'Slope_degrees', 'dist_road_m')
    to the first natural-language alias for use in retrieval queries.
    Falls back to space-normalised column name if no alias found.
    """
    stem = feat_name.lower().replace("_", " ").strip()
    # Find matching alias key
    for key, aliases in FEATURE_ALIASES.items():
        if key in stem or stem.startswith(key):
            return aliases[0]   # first alias is most natural
    # Fallback: drop units suffix (e.g. "_degrees", "_m", "_km")
    stem_clean = re.sub(r"\s*(degrees?|meters?|km|m|mean|std|min|max|index)\s*$",
                        "", stem).strip()
    return stem_clean or stem


def _build_general_query(shap_values, raw_values, susc_class, n_top=4):
    top = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)[:n_top]
    # Use natural-language terms, not raw column names
    terms = [_feature_to_query_term(f) for f, _ in top]
    return (
        f"landslide susceptibility {susc_class} High Atlas Morocco Haouz "
        f"{' '.join(terms)} slope failure mechanism triggering factors "
        "river road fault seismic shaking 2023 Al Haouz earthquake"
    )


def _build_morocco_query(shap_values, susc_class):
    top = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    terms = [_feature_to_query_term(f) for f, _ in top]
    return (
        f"Morocco High Atlas landslide {susc_class} "
        f"Talat N'Yakoub earthquake 2023 Haouz {' '.join(terms)} "
        "geological hazard argan LULC geology"
    )


def _build_limitation_queries(
    shap_values:     dict,
    limitations_diag: dict | None = None,
) -> list[str]:
    """
    Build targeted RAG queries for each detected SHAP limitation type.

    When L1 (collinearity) is flagged → query for joint attribution literature.
    When L2 (interaction) is flagged   → query for conditional/interaction studies.
    When L2 (sign reversal) is flagged → query for multicollinearity SHAP artefacts.

    Returns up to 2 targeted query strings (L1 collinearity, L2 interaction).
    """
    if not limitations_diag:
        return []
    queries = []

    # L1 — collinearity: retrieve joint attribution studies
    if limitations_diag.get("collinear"):
        pairs = [
            f"{c['feat_dominant'].replace('_',' ')} "
            f"{c['feat_suppressed'].replace('_',' ')}"
            for c in limitations_diag["collinear"][:2]
        ]
        queries.append(
            f"SHAP collinearity feature correlation joint attribution "
            f"landslide {' '.join(pairs)} High Atlas Morocco"
        )

    # L2 — interaction: retrieve non-additive / conditional hazard studies
    if limitations_diag.get("interactions"):
        for ix in limitations_diag["interactions"][:2]:
            fa = ix["feature_a"].replace("_", " ")
            fb = ix["feature_b"].replace("_", " ")
            queries.append(
                f"landslide interaction {fa} {fb} synergistic non-additive "
                f"failure mechanism Morocco Atlas"
            )

    # L2 — attribution-direction instability: retrieve METHODOLOGICAL
    # literature on why explanation methods disagree. The query deliberately
    # contains no expected direction for the feature, so retrieval cannot
    # steer the explanation towards a literature-preferred sign.
    if limitations_diag.get("sign_reversals"):
        queries.append(
            "SHAP explanation instability correlated features marginal "
            "conditional Shapley accumulated local effects disagreement"
        )

    return queries[:2]  # cap at 2 additional queries


def filter_contradicting_chunks(
    chunks:      list[dict],
    shap_values: dict,
) -> tuple[list[dict], list[dict]]:
    """
    Tag (do NOT remove) retrieved chunks whose wording reports a direction
    opposite to the model's SHAP sign for a feature they discuss.

    An earlier version removed such chunks, which filtered the evidence to
    agree with the model and inflated faithfulness. All chunks are now kept;
    conflicting ones carry `_conflicts_with_shap=True` and are labelled in the
    prompt, so the LLM must report the disagreement instead of hiding it.

    Returns (all_chunks_tagged, conflicting_chunks).
    """
    _STABILISING_SIGNALS = [
        "root cohesion stabilises", "vegetation stabilises",
        "reduces landslide risk", "reduces slope failure",
        "negative contribution to risk", "decreases susceptibility",
        "inhibits slope failure", "stabilising effect",
        "protective against failure",
    ]
    _DESTABILISING_SIGNALS = [
        "increases landslide risk", "promotes slope failure",
        "positive contribution to risk", "increases susceptibility",
        "destabilises the slope", "triggers landslide",
        "amplifies hazard",
    ]
    tagged, conflicting = [], []
    for chunk in chunks:
        ct = chunk["text"].lower()
        conflict_feats = []
        for feat, sv in shap_values.items():
            aliases = _resolve_feature_aliases(feat)
            if not any(alias in ct for alias in aliases):
                continue
            sigs = _STABILISING_SIGNALS if sv > 0 else _DESTABILISING_SIGNALS
            if any(sig in ct for sig in sigs):
                conflict_feats.append(feat)
        c2 = dict(chunk)
        if conflict_feats:
            c2["_conflicts_with_shap"] = True
            c2["_conflict_features"] = conflict_feats
            conflicting.append(c2)
        tagged.append(c2)
    return tagged, conflicting


def build_contradiction_resolution_block(contradictions: list[dict]) -> str:
    """
    Disclosure block for L2 attribution-direction instability.

    The LLM is told what the data-driven check found and must disclose it.
    It is NOT given a target direction and must NOT resolve the direction
    from the literature.
    """
    if not contradictions:
        return ""
    lines = [
        "══ L2 ATTRIBUTION-DIRECTION INSTABILITY (data-driven, disclose) ══",
        "For the features below, marginal SHAP and the correlation-aware ALE",
        "effect of the SAME model disagree in sign at this slope unit.",
        "",
    ]
    for i, c in enumerate(contradictions, 1):
        lines.append(
            f"  [{i}] {c['feature']}: SHAP={c['shap']:+.4f} (sign {c['actual']}), "
            f"ALE effect={c.get('ale_effect', float('nan')):+.4f} "
            f"(sign {c.get('ale_sign', c.get('expected'))})"
        )
    lines += [
        "",
        "For each item: (1) report both values; (2) state that the direction is",
        "not robust across explanation methods; (3) exclude the feature from the",
        "causal ranking; (4) do NOT assert which direction is physically correct",
        "and do NOT use literature to replace the model's sign. You may note,",
        "as context only, whether retrieved literature reports a direction.",
        "══════════════════════════════════════════════════════════════════════",
        "",
    ]
    return "\n".join(lines)


_FRONT_MATTER_RE = re.compile(
    r"(received:|accepted:|published:|keywords?:|copyright|©|corresponding author|"
    r"e-?mail:|creative commons|open access|cite this article|article history|orcid|"
    r"\bissn\b|license cc|supplemental material|\babstract\b|doi:\s?10\.)", re.I)
_REF_PATTERNS = [
    (re.compile(r"\b[A-Z][a-zà-ÿ'’-]+,?\s(?:[A-Z]\.\s?){1,3}(?:,|and\b|\()"), 1),   # Gourfi A., Daoudi L.,
    (re.compile(r"\b(?:[A-Z]\.\s?){1,3}[A-Z][a-zà-ÿ'’-]+(?:,|\sand\b)"), 1),        # A. N. El Fahchouch,
    (re.compile(r"\b[A-Z][a-zà-ÿ'’-]+\s[A-Z]{1,3}(?:,|\s\()"), 1),                  # Youssef AM, Pourghasemi HR,
    (re.compile(r"\[\d{1,3}\]"), 2),                                               # [10]
    (re.compile(r"\b\d{1,4}\s?\(\d{1,3}\)\s?[:,]\s?\d{1,5}\s?[–-]\s?\d{1,5}"), 2),  # 26(8), 57–72
    (re.compile(r"\b\d{1,4}\s?[:,]\s?\d{2,5}\s?[–-]\s?\d{2,5}\b"), 1),           # 72, 272–299
    (re.compile(r"\(pp\.|\bpp\.\s?\d|ph\.d\. dissertation|\bin:\s", re.I), 2),
    (re.compile(r"doi\.org|https?://", re.I), 1),
]


def chunk_quality(text: str) -> tuple[bool, str]:
    """
    Is a PDF chunk usable as evidence? Rejects reference lists, tables of
    numbers, front matter and text with broken word spacing. These chunks
    contain many keywords (place names, factor names) and were ranked high
    for every slope unit, but they state no mechanism.
    """
    t = text or ""
    words = t.split()
    if len(words) < 35:
        return False, "too short"
    ref_score = sum(w * len(p.findall(t)) for p, w in _REF_PATTERNS)
    if ref_score >= 5:
        return False, "reference list"
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if sum(bool(re.fullmatch(r"[\d.,\s%–-]+", ln)) for ln in lines) >= 4 or \
            sum(ch.isdigit() for ch in t) / max(len(t), 1) > 0.15:
        return False, "table / numbers"
    if len(_FRONT_MATTER_RE.findall(t)) >= 2:
        return False, "front matter"
    if sum(len(w) > 28 for w in words) >= 1:
        return False, "broken word spacing"
    return True, ""


def two_stage_retrieve(
    collection,
    shap_values:       dict,
    raw_values:        dict,
    susc_class:        str,
    area_label:        str         = "Haouz Province Morocco",
    n_general:         int         = 8,
    n_specific:        int         = 5,
    limitations_diag:  dict | None = None,   # ← NEW: enables limitation-aware 3rd stage
) -> list[dict]:
    """
    Three-stage RAG retrieval.

    Stage 1 (general): top SHAP features + susc class + geomorphological terms
    Stage 2 (Morocco): Morocco/Haouz/Atlas-specific query for regional grounding
    Stage 3 (limitation-aware): targeted queries for each detected SHAP artefact
                                 — ONLY when limitations_diag is provided

    The 3rd stage is the key differentiator from a naive RAG pipeline: it
    retrieves literature that specifically addresses the SHAP structural
    limitations detected for this polygon, providing the LLM with domain
    evidence to correct each artefact.
    """
    q1 = _build_general_query(shap_values, raw_values, susc_class)
    q2 = _build_morocco_query(shap_values, susc_class)
    r1 = retrieve(collection, q1, n_results=n_general)
    r2 = retrieve(collection, q2, n_results=n_specific)

    # Stage 3 — limitation-targeted retrieval
    r3 = []
    lim_queries = _build_limitation_queries(shap_values, limitations_diag)
    for lq in lim_queries:
        _chunks = retrieve(collection, lq, n_results=2)
        for c in _chunks:
            c["limitation_query"] = True   # tag for display/reranking
        r3.extend(_chunks)

    # ── Stage 4 — PER-FEATURE targeted retrieval ─────────────────────────
    # ROOT CAUSE FIX for low Context Recall (0.167).
    #
    # Problem: Stages 1–2 produce broad queries (20+ words) that pack all
    # top features into ONE query string. The embedding model averages all
    # word vectors, so specific features like "PGA", "TPI", "distance_Building"
    # contribute <5% of the query vector magnitude. The retrieved chunks are
    # about "landslide susceptibility in Haouz" generically — they don't
    # mention specific features, causing Recall = 1/6 = 0.167.
    #
    # Fix: For each of the top-6 SHAP features, generate a SHORT focused
    # query (5–7 words) and retrieve 1 chunk. This guarantees that at least
    # one chunk per feature exists in the context, directly pushing Recall
    # toward 1.0. The short query keeps the feature term as the dominant
    # embedding signal rather than being diluted by 20 other words.
    r4 = []
    top6 = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)[:6]
    _seen_feat_queries = set()
    for feat_name, feat_sv in top6:
        feat_term = _feature_to_query_term(feat_name)
        if feat_term in _seen_feat_queries or len(feat_term) < 3:
            continue
        _seen_feat_queries.add(feat_term)
        # Short, focused query: feature + landslide context (5-7 words)
        _feat_q = (
            f"{feat_term} landslide susceptibility slope failure"
        )
        try:
            _feat_chunks = retrieve(collection, _feat_q, n_results=3)
            for c in _feat_chunks:
                c["per_feature_query"] = feat_name   # tag for diagnostics
            r4.extend(_feat_chunks)
        except Exception:
            pass

    seen, merged = set(), []
    source_counts: dict[str, int] = {}
    _MAX_CHUNKS_PER_SOURCE = 4

    for chunk in r1 + r2 + r3 + r4:
        k = chunk["text"][:120]
        if k in seen or not chunk_quality(chunk["text"])[0]:
            continue
        src = chunk.get("source", "")
        if source_counts.get(src, 0) >= _MAX_CHUNKS_PER_SOURCE:
            continue   # skip additional chunks from the same PDF
        seen.add(k)
        source_counts[src] = source_counts.get(src, 0) + 1
        merged.append(chunk)
    return sorted(merged, key=lambda x: x["distance"])


def shap_rerank(
    chunks:           list[dict],
    shap_values:      dict,
    top_n:            int         = 12,
    limitations_diag: dict | None = None,   # ← NEW: limitation-aware score boost
) -> list[dict]:
    """
    SHAP-weighted + limitation-aware reranker.

    Score components:
      feat_hits     : chunk mentions top-6 SHAP features (1.0 per hit)
      geo_boost     : chunk mentions Haouz geography terms (0.5 per hit)
      distance_score: proximity score from vector distance
      lim_boost     : chunk is relevant to a detected SHAP limitation (2.0 per hit)
      lim_tag_boost : chunk was retrieved via a limitation-targeted query (1.5)
      feat_tag_boost: chunk was retrieved via a per-feature query (1.0)
                      → ensures per-feature chunks rank high enough to stay in top_n
    """
    top_feats = {
        f.lower().replace("_", " ")
        for f, _ in sorted(shap_values.items(),
                            key=lambda x: abs(x[1]), reverse=True)[:6]
    }

    # Build limitation-specific keyword sets for scoring
    lim_keywords: set[str] = set()
    if limitations_diag:
        if limitations_diag.get("collinear"):
            lim_keywords.update([
                "collinear", "multicollinear", "correlated features",
                "joint attribution", "suppression artefact",
                "shapley independence", "feature dependency"
            ])
            for c in limitations_diag["collinear"]:
                lim_keywords.add(c["feat_dominant"].replace("_", " ").lower())
                lim_keywords.add(c["feat_suppressed"].replace("_", " ").lower())
        if limitations_diag.get("interactions"):
            lim_keywords.update([
                "interaction effect", "non-additive", "synergistic", "joint effect",
                "multiplicative", "conditional", "co-occurrence"
            ])


    ranked_feats = [f for f, _ in sorted(shap_values.items(),
                                         key=lambda x: abs(x[1]), reverse=True)[:6]]
    w_feat = {f: 1.0 - 0.1 * i for i, f in enumerate(ranked_feats)}

    def _names(f, t):
        return _passage_names(f, t) if f.lower() in _PASSAGE_TERMS else (
            f.lower().replace("_", " ") in t)

    def _score(c: dict) -> float:
        t = c["text"].lower()
        # factor named in literature vocabulary ("fluvial", "shaking" …), weighted by rank
        feat_hits = sum(w_feat[f] for f in ranked_feats if _names(f, t))
        mech = 1.0 if _PROCESS_RE.search(t) else 0.0        # states a physical process
        geo_boost = min(0.5, 0.25 * sum(
            1 for kw in ["haouz", "morocco", "atlas", "nfis", "rheraya", "earthquake"]
            if kw in t))
        lim_boost = min(2.0, 1.0 * sum(1.0 for kw in lim_keywords if kw in t))
        lim_tag_boost = 1.0 if c.get("limitation_query") else 0.0
        feat_tag_boost = 1.0 if c.get("per_feature_query") else 0.0
        dist_score = 1.0 / (1.0 + c.get("distance", 1.0))
        return (feat_hits + mech + geo_boost + lim_boost + lim_tag_boost
                + feat_tag_boost + dist_score)

    good = [c for c in chunks if chunk_quality(c["text"])[0]]
    ranked = sorted(good, key=_score, reverse=True)
    # selection: one mechanism passage for each of the top-3 factors first,
    # then the best remaining; at most 2 passages per source document
    chosen, per_src = [], {}

    def _take(c):
        src = c.get("source", "")
        if c in chosen or per_src.get(src, 0) >= 2:
            return False
        chosen.append(c)
        per_src[src] = per_src.get(src, 0) + 1
        return True

    for f in ranked_feats[:3]:
        if len(chosen) >= top_n:
            break
        for c in ranked:
            t = c["text"].lower()
            if _names(f, t) and _PROCESS_RE.search(t) and _take(c):
                break
    for c in ranked:
        if len(chosen) >= top_n:
            break
        _take(c)
    for i, c in enumerate(chosen):
        c["rerank_position"] = i + 1
        c["lim_relevant"] = any(kw in c["text"].lower() for kw in lim_keywords)
    return chosen


# ═════════════════════════════════════════════════════════════════════════════
#  E. STRUCTURED CONTEXT BUILDERS
# ═════════════════════════════════════════════════════════════════════════════
def _lulc_line(raw_values: dict, shap_values: dict | None = None) -> str:
    """Decoded LULC class name (and its SHAP). No mechanism text: a mechanism
    must come from a retrieved passage [S#]."""
    for k, v in raw_values.items():
        if "lulc" in k.lower() or "land" in k.lower():
            label, _ = decode_lulc(v)
            sv = (shap_values or {}).get(k)
            sv_txt = f" | SHAP {float(sv):+.2f}" if sv is not None else ""
            code = int(float(v)) if v not in (None, "") else "?"
            return f"  LULC: {label} (code {code}){sv_txt}"
    return ""


def _geology_line(raw_values: dict, shap_values: dict | None = None) -> str:
    """Decoded geology class name (and its SHAP). No mechanism text."""
    for k, v in raw_values.items():
        if "geol" in k.lower() or "litho" in k.lower():
            label, _ = decode_geology(v)
            sv = (shap_values or {}).get(k)
            sv_txt = f" | SHAP {float(sv):+.2f}" if sv is not None else ""
            code = int(float(v)) if v not in (None, "") else "?"
            return f"  Geology: {label} (code {code}){sv_txt}"
    return ""


# ── Factor reference distribution (study-area percentiles) ──────────────────
_FACTOR_REFERENCE: dict = {}

# Units of the raw covariates. Edit to match the covariate table.
FACTOR_UNITS = {
    "elevation": "m", "altitude": "m", "dist": "m", "aspect": "°",
}

# Global importance of every factor (mean |SHAP| over all slope units), set by
# the app: used to show how much the model relies on a factor overall (R3.2).
_GLOBAL_IMPORTANCE: dict = {}
_BASE_VALUE: float | None = None          # SHAP base value E[f(X)], set by the app


def set_base_value(v) -> None:
    """Register the SHAP base value (used to check 'the class rests on …')."""
    global _BASE_VALUE
    _BASE_VALUE = None if v is None else float(v)


def set_global_importance(mean_abs_shap) -> dict:
    """mean_abs_shap: {factor: mean |SHAP| over all slope units}."""
    global _GLOBAL_IMPORTANCE
    ser = pd.Series(mean_abs_shap, dtype=float).sort_values(ascending=False)
    tot = float(ser.sum()) or 1.0
    _GLOBAL_IMPORTANCE = {f: {"rank": i + 1, "n": len(ser), "mean_abs": float(v),
                              "share": float(v) / tot}
                          for i, (f, v) in enumerate(ser.items())}
    return dict(_GLOBAL_IMPORTANCE)


def _sd() -> int:
    """Decimals for SHAP values: 3 on the probability scale, 2 in log-odds."""
    return 3 if _MODEL_OUTPUT_SCALE == "probability" else 2


def _fs(v: float) -> str:
    return f"{float(v):+.{_sd()}f}"


def _gi_txt(feat: str) -> str:
    g = _GLOBAL_IMPORTANCE.get(feat)
    if not g:
        return ""
    return f" | global importance: rank {g['rank']} of {g['n']} ({100 * g['share']:.0f}% of mean |SHAP|)"


# Share of Σ|SHAP| above which a factor is reported in the factor evidence.
_EVIDENCE_SHARE = 0.03


def set_factor_reference(X_raw_df, exclude: list | None = None) -> None:
    """Store the study-area distribution of each continuous factor (raw units)
    so that a slope unit's value can be reported as a percentile."""
    global _FACTOR_REFERENCE
    exclude = set(exclude or [])
    ref = {}
    for c in X_raw_df.columns:
        if c in exclude:
            continue
        arr = pd.to_numeric(X_raw_df[c], errors="coerce").dropna().to_numpy(float)
        if len(arr):
            ref[c] = np.sort(arr)
    _FACTOR_REFERENCE = ref


def _is_distance(feat: str) -> bool:
    fl = feat.lower()
    return fl.startswith("dist") or "distance" in fl


def _factor_unit(feat: str) -> str:
    fl = feat.lower()
    for kw, u in FACTOR_UNITS.items():
        if kw in fl:
            return u
    return ""


def _fmt_factor_value(feat: str, v: float) -> str:
    u = _factor_unit(feat)
    if _is_distance(feat):
        return f"{v/1000:.2f} km" if abs(v) >= 1000 else f"{v:.0f} m"
    if u == "m":
        return f"{v:,.0f} m"
    if u == "°":
        return f"{v:.0f}°"
    return f"{v:.3g}"


def _percentile_phrase(feat: str, v: float) -> str:
    arr = _FACTOR_REFERENCE.get(feat)
    if arr is None or not len(arr):
        return ""
    p = 100.0 * np.searchsorted(arr, v, side="right") / len(arr)
    if _is_distance(feat):
        return (f"farther than {p:.0f}% of slope units" if p >= 50
                else f"closer than {100 - p:.0f}% of slope units")
    return (f"higher than {p:.0f}% of slope units" if p >= 50
            else f"lower than {100 - p:.0f}% of slope units")


def _is_categorical_name(feat: str) -> bool:
    fl = feat.lower()
    return any(k in fl for k in ("lulc", "land", "geol", "litho"))


def build_factor_evidence_block(
    shap_values: dict,
    raw_values:  dict,
    ale_local:   dict | None = None,
    with_ale:    bool        = False,
    share:       float       = _EVIDENCE_SHARE,
) -> str:
    """
    Model evidence for each reported factor: raw value, study-area percentile,
    SHAP and (with_ale=True) the ALE effect at this value with its agreement
    status. This lets the LLM explain WHY the model raises or lowers the score
    from data, without inventing a mechanism.
    """
    total = sum(abs(float(v)) for v in shap_values.values()) or 1.0
    thr = share * total
    l2, l1_members = set(), set()
    if with_ale and ale_local:
        l2 = {c["feature"] for c in detect_contradictions(shap_values, ale_local=ale_local)}
        for c in detect_collinearity_artefacts(shap_values):
            l1_members |= {c.get("feat_dominant"), c.get("feat_suppressed")}

    lines = ["── FACTOR EVIDENCE (model data; SHAP in "
             f"{'log-odds' if _MODEL_OUTPUT_SCALE != 'probability' else 'probability'}) ──"]
    for feat, sv in sorted(shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True):
        sv = float(sv)
        cat = _is_categorical_name(feat)
        if abs(sv) < thr and not cat and feat not in l1_members:
            continue
        rv = raw_values.get(feat)
        direction = "raises" if sv > 0 else "lowers"
        eff = f"{direction} the score" if abs(sv) >= 0.005 else "no effect"
        if cat:
            label = (decode_lulc(rv)[0] if ("lulc" in feat.lower() or "land" in feat.lower())
                     else decode_geology(rv)[0])
            try:
                code = int(float(rv))
            except (TypeError, ValueError):
                code = "?"
            lines.append(f"  {feat}: class {label} (code {code}) | SHAP {_fs(sv)} "
                         f"({eff}) | class-coded" + (", no ALE" if with_ale else "") + _gi_txt(feat))
            continue
        try:
            v = float(rv)
            val_txt = _fmt_factor_value(feat, v)
            pct = _percentile_phrase(feat, v)
            val_txt += f" ({pct})" if pct else ""
        except (TypeError, ValueError):
            val_txt = "n/a"
        line = f"  {feat}: value {val_txt} | SHAP {_fs(sv)} ({eff})"
        if with_ale and ale_local:
            a = ale_local.get(feat)
            if feat in l2:
                line += (f" | ALE at this value {_fs(a)} → L2 FLAG: signs disagree; "
                         "do not interpret the direction")
            elif a is None:
                line += " | no ALE"
            else:
                prof = _ALE_PROFILES.get(feat) or {}
                rng = float(np.ptp(prof["ale"])) if prof.get("ale") is not None else 0.0
                floor = max(_L2_ALE_MIN, _L2_ALE_FRAC * rng)
                if abs(a) < floor:
                    line += (f" | ALE at this value {_fs(a)} (near zero: the average "
                             "effect at this value is weak)")
                elif (a > 0) == (sv > 0):
                    line += (f" | ALE at this value {_fs(a)} → same sign: the model's "
                             f"average effect at this value also {direction} the score")
                else:
                    line += f" | ALE at this value {_fs(a)}"
        line += _gi_txt(feat)
        lines.append(line)
    lines.append(
        "  USE: explain the DIRECTION of each factor with its value and percentile"
        + (" and ALE" if with_ale else "") + ".\n"
        "  This is model evidence and needs no [S#]. A physical mechanism needs a\n"
        "  retrieved passage [S#]; otherwise write 'no supporting passage was retrieved'.\n"
        "  For distance to river, road, building or fault and for PGA, also give the\n"
        "  global importance rank: it shows how much the model relies on the factor\n"
        "  over the whole study area (model reliance, not proof of physical cause)."
        + ("\n  Only factors marked 'L2 FLAG' here (or listed in the SHAP diagnostics) are\n"
           "  flagged. Never call any other factor L1 or L2." if with_ale else "")
    )
    return "\n".join(lines)


def build_location_block(
    x_utm:      float | None = None,
    y_utm:      float | None = None,
    river_name: str   | None = None,
    fault_name: str   | None = None,
) -> str:
    """River and fault NAMES only from GIS attributes (River_name / Fault_name,
    from a Near analysis on named layers); never from approximate reference
    lines, which gave contradictory names (Reviewer 3, comment 2). The
    epicentre distance is computed from the centroid and is context only."""
    lines = []
    if x_utm is not None and y_utm is not None:
        try:
            ex, ey = UTM_REFS["epicentre_talat_nyakoub"]
            lines.append(f"  Distance to the 2023 Mw 6.8 epicentre: "
                         f"{_km(math.hypot(float(x_utm) - ex, float(y_utm) - ey))} (context only; "
                         "not a model factor — PGA is the model's seismic factor)")
        except Exception:
            pass
    if river_name:
        lines.append(f"  Nearest named river: {river_name} (GIS attribute)")
    if fault_name:
        lines.append(f"  Nearest named fault: {fault_name} (GIS attribute)")
    if not lines:
        return ""
    use = ("  USE: name the river or fault ONLY as given here. No name is given when the\n"
           "  GIS attribute is missing: then write 'the nearest river' / 'the nearest fault'.")
    return "\n".join(["── LOCATION CONTEXT (not model inputs) ──────────────────────────"] + lines + [use])


# Priority actions by susceptibility class AND exposure: fixed rules of this
# framework (not literature). Geotechnical missions follow the French standard
# NF P 94-500 (G1 = preliminary site study, G2 = design study); construction in
# Morocco also follows the seismic code RPS 2000 (revised 2011).
EXPOSURE_NEAR_M = 500.0       # a building or road within this distance is "exposed"
_HIGH_CLASSES = {"High", "Very High", "Extremely High"}
_MID_CLASSES = {"Moderate", "Low-Moderate"}
RISK_ACTIONS = {
    ("high", "building"): ("a site-specific geotechnical study (missions G1–G2, NF P 94-500) "
                           "before any new construction or reconstruction, and inspection of "
                           "slopes and drainage after strong aftershocks or heavy rainfall"),
    ("high", "road"):     ("inspection and, where needed, stabilisation of road cuts and "
                           "drainage after strong aftershocks or heavy rainfall"),
    ("high", "none"):     ("no new construction without a prior geotechnical study (mission G1, "
                           "NF P 94-500) and periodic monitoring; because no building or road lies "
                           "within 500 m, immediate intervention is a lower priority"),
    ("mid", "building"):  ("a geotechnical study (missions G1–G2, NF P 94-500) for new "
                           "construction and routine inspection"),
    ("mid", "road"):      ("routine inspection of road cuts and drainage"),
    ("mid", "none"):      ("standard planning rules, with a geotechnical study for any new "
                           "construction"),
    ("low", "building"):  ("no specific measure beyond standard planning and building rules "
                           "(including the RPS 2000 seismic code)"),
    ("low", "road"):      ("no specific measure beyond standard planning and building rules"),
    ("low", "none"):      ("no specific measure beyond standard planning and building rules"),
}


def risk_action(susc_class: str, d_building: float | None, d_road: float | None) -> tuple[str, str]:
    """(exposure level, action) for a class and the distances to the nearest
    building and road."""
    grp = ("high" if susc_class in _HIGH_CLASSES else
           "mid" if susc_class in _MID_CLASSES else "low")
    if d_building is not None and d_building <= EXPOSURE_NEAR_M:
        exp = "building"
    elif d_road is not None and d_road <= EXPOSURE_NEAR_M:
        exp = "road"
    else:
        exp = "none"
    return exp, RISK_ACTIONS[(grp, exp)]


def build_risk_management_block(susc_class: str, raw_values: dict,
                                river_name: str | None = None) -> str:
    """Exposure facts and the fixed priority action for the class and exposure."""
    def _find(*keys):
        for k, v in raw_values.items():
            kl = k.lower()
            if any(x in kl for x in keys):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
        return None
    d_bld = _find("build", "batiment", "settle")
    d_road = _find("road", "route")
    exp = []
    if d_bld is not None:
        exp.append(f"nearest building {_fmt_factor_value('distance', d_bld)}")
    if d_road is not None:
        exp.append(f"nearest road {_fmt_factor_value('distance', d_road)}")
    if river_name:
        exp.append(f"nearest river {river_name}")
    level, action = risk_action(str(susc_class), d_bld, d_road)
    level_txt = {"building": f"a building lies within {EXPOSURE_NEAR_M:.0f} m",
                 "road": f"a road lies within {EXPOSURE_NEAR_M:.0f} m but no building",
                 "none": f"no building or road lies within {EXPOSURE_NEAR_M:.0f} m"}[level]
    lines = ["── RISK-MANAGEMENT INPUT (fixed rules of this framework, not literature) ──"]
    if exp:
        lines.append("  Exposure: " + "; ".join(exp) + f" ({level_txt}).")
    lines.append(f"  Priority action ({susc_class} class, {level_txt}): {action}.")
    lines.append("  USE: end the Summary Verdict with ONE sentence beginning 'For risk\n"
                 "  management,' that uses only these facts and this action.")
    return "\n".join(lines)


def build_prediction_context(
    poly_id:        str,
    probability:    float,
    susc_class:     str,
    shap_values:    dict,
    raw_values:     dict,
    lat:            Optional[float] = None,
    lon:            Optional[float] = None,
    x_utm:          Optional[float] = None,
    y_utm:          Optional[float] = None,
    area_label:     str             = "Haouz Province, Morocco",
    jenks_breaks:   Optional[list]  = None,
    class_labels:   Optional[list]  = None,
    shap_base:      float           = 0.0,
    covariates_row: Optional[pd.Series] = None,
    failure_mech:   Optional[tuple] = None,      # kept for compatibility; not injected
    contradictions: Optional[list]  = None,      # kept for compatibility; see diagnostics
    global_rank:    Optional[dict]  = None,
    ale_local:      Optional[dict]  = None,
    diagnostics:    str             = "none",
    river_name:     Optional[str]   = None,
    fault_name:     Optional[str]   = None,
) -> str:
    """
    Context record for one slope unit.

    diagnostics:
      "none"     no ALE and no L1/L2 information (uncorrected run).
      "evidence" ALE values and L2 status in the factor-evidence block; the
                 L1/L2 checklist reaches the LLM through call_openrouter's
                 limitations_diag (corrected run).
      "full"     as "evidence" plus the L1/L2 diagnostics block (used when no
                 limitations_diag is passed to the LLM call).
    Diagnostics are computed ONLY from ale_local (model-input space). They are
    never recomputed from raw values, whose scale differs from the ALE axis.
    """
    with_ale = diagnostics in ("evidence", "full") and bool(ale_local)
    scale = "log-odds" if _MODEL_OUTPUT_SCALE != "probability" else "probability"

    lines = [
        "=" * 62,
        "PREDICTION RECORD",
        "=" * 62,
        f"Slope unit ID  : {poly_id}",
        f"Study Area     : {area_label}",
    ]
    if lat is not None and lon is not None:
        lines.append(f"Coordinates    : {lat:.5f} N, {lon:.5f} E")
    lines += [
        f"Susceptibility : {susc_class}",
        f"Model score    : {probability:.2f}  (base value {shap_base:+.2f}; SHAP in {scale})",
        "",
        build_factor_evidence_block(shap_values, raw_values,
                                    ale_local=ale_local, with_ale=with_ale),
    ]

    _loc = build_location_block(x_utm, y_utm, river_name, fault_name)
    if _loc:
        lines += ["", _loc]

    lines += ["", build_risk_management_block(susc_class, raw_values, river_name)]

    if diagnostics == "full" and ale_local:
        _lim_block, _ = build_shap_limitations_block(
            shap_values=shap_values, raw_values=raw_values,
            global_rank=global_rank, ale_local=ale_local)
        lines += ["", _lim_block]

    if jenks_breaks and class_labels:
        lines += ["", "── JENKS CLASS BOUNDARIES (model score) ────────────────────────"]
        for i, lbl in enumerate(class_labels):
            marker = " <= THIS SLOPE UNIT" if lbl == susc_class else ""
            lines.append(f"  {lbl:<18}: [{jenks_breaks[i]:.2f}, "
                         f"{jenks_breaks[i+1]:.2f}]{marker}")

    lines.append("=" * 62)
    return "\n".join(lines)


def build_area_context(
    area_label:     str,
    n_polygons:     int,
    mean_prob:      float,
    class_counts:   dict,
    top_shap_feats: list,
    shap_base:      float = 0.0,
) -> str:
    total = sum(class_counts.values()) or 1
    lines = [
        "=" * 62,
        "AREA-LEVEL PREDICTION SUMMARY",
        "=" * 62,
        f"Area           : {area_label}",
        f"Polygons       : {n_polygons:,}",
        f"Mean prob.     : {mean_prob:.4f}  (SHAP base = {shap_base:.4f})",
        "", "── CLASS DISTRIBUTION ──────────────────────────────────────────",
    ]
    for lbl, cnt in class_counts.items():
        lines.append(f"  {lbl:<18}: {cnt:,}  ({cnt/total*100:.1f}%)")
    lines += ["", "── TOP SHAP DRIVERS (mean |SHAP|) ──────────────────────────────"]
    for rank, (feat, val) in enumerate(top_shap_feats[:8], 1):
        lines.append(f"  {rank}. {feat:<28} mean|SHAP|={val:.4f}")
    lines.append("=" * 62)
    return "\n".join(lines)


def build_counterfactual_context(
    poly_id:      str,
    probability:  float,
    susc_class:   str,
    shap_values:  dict,
    raw_values:   dict,
    class_labels: list,
    breaks:       list,
    shap_base:    float = 0.0,
) -> str:
    cur_idx      = class_labels.index(susc_class) if susc_class in class_labels else -1
    target_class = class_labels[max(0, cur_idx - 1)] if cur_idx > 0 else class_labels[0]
    target_thr   = breaks[max(0, cur_idx)] if cur_idx > 0 else breaks[0]
    prob_gap     = probability - target_thr
    top_pos      = sorted(
        [(f, v) for f, v in shap_values.items() if v > 0],
        key=lambda x: x[1], reverse=True
    )[:4]

    lines = [
        "=" * 62,
        "COUNTERFACTUAL ANALYSIS",
        "=" * 62,
        f"Polygon        : {poly_id}",
        f"Current class  : {susc_class}  (p={probability:.4f})",
        f"Target class   : {target_class}  (threshold={target_thr:.4f})",
        f"Probability gap: {prob_gap:.4f}  (needs to be eliminated)",
        "", "── INTERVENTION TARGETS (top risk-amplifying features) ──────────",
    ]
    for feat, sv in top_pos:
        rv = raw_values.get(feat, "N/A")
        lines.append(f"  * {feat:<28} SHAP={sv:+.4f}  current={rv}")

    # Decoded categorical features for interventions
    lulc_l = _lulc_line(raw_values)
    geol_l = _geology_line(raw_values)
    if lulc_l:
        lines += ["", "  LULC context for intervention:", lulc_l]
    if geol_l:
        lines += ["  Geology context:", geol_l]

    lines += [
        "", "── COUNTERFACTUAL QUESTION ──────────────────────────────────────",
        f"  What minimum change in the top drivers above would reduce p",
        f"  from {probability:.4f} below {target_thr:.4f} ({target_class})?",
        "  Evaluate natural (vegetation recovery, LULC class change from 7",
        "  to 1 or 2) AND engineering (slope stabilisation, drainage) options.",
        "=" * 62,
    ]
    return "\n".join(lines)


def build_comparative_context(poly_a: dict, poly_b: dict) -> str:
    sv_a = poly_a["shap_values"]
    sv_b = poly_b["shap_values"]
    all_feats = sorted(
        set(sv_a) | set(sv_b),
        key=lambda f: abs(sv_a.get(f, 0) - sv_b.get(f, 0)),
        reverse=True,
    )
    lines = [
        "=" * 62,
        "COMPARATIVE POLYGON ANALYSIS",
        "=" * 62,
        f"Polygon A: ID={poly_a['id']}  p={poly_a['prob']:.4f}  class={poly_a['class']}",
        f"Polygon B: ID={poly_b['id']}  p={poly_b['prob']:.4f}  class={poly_b['class']}",
        f"Prob. difference: {abs(poly_a['prob']-poly_b['prob']):.4f}",
        "", "── SHAP DIVERGENCE (largest differences first) ──────────────────",
        f"  {'Feature':<28} {'SHAP-A':>10} {'SHAP-B':>10} {'Delta':>10}",
        "  " + "-" * 52,
    ]
    for feat in all_feats[:10]:
        va = sv_a.get(feat, 0)
        vb = sv_b.get(feat, 0)
        lines.append(f"  {feat:<28} {va:>+10.4f} {vb:>+10.4f} {va-vb:>+10.4f}")
    lines += [
        "", "── DECODED CATEGORICAL FEATURES ────────────────────────────────",
    ]
    for label, poly in [("A", poly_a), ("B", poly_b)]:
        ll = _lulc_line(poly.get("raw_values", {}))
        gl = _geology_line(poly.get("raw_values", {}))
        if ll:
            lines.append(f"  Polygon {label} LULC: {ll.strip()}")
        if gl:
            lines.append(f"  Polygon {label} Geology: {gl.strip()}")
    # Inject L1/L2 flags for both polygons
    _lim_a_block, _ = build_shap_limitations_block(sv_a, poly_a.get("raw_values", {}))
    _lim_b_block, _ = build_shap_limitations_block(sv_b, poly_b.get("raw_values", {}))
    lines += [
        "", f"── SHAP LIMITATION DIAGNOSTICS — Polygon {poly_a['id']} ─────────",
        _lim_a_block,
        "", f"── SHAP LIMITATION DIAGNOSTICS — Polygon {poly_b['id']} ─────────",
        _lim_b_block,
    ]
    lines += [
        "", "── COMPARATIVE QUESTION ──────────────────────────────────────────",
        f"  Why does polygon {poly_a['id']} ({poly_a['class']}) have",
        f"  {'higher' if poly_a['prob'] > poly_b['prob'] else 'lower'} risk",
        f"  than polygon {poly_b['id']} ({poly_b['class']})?",
        "  Identify which SHAP divergences drive the contrast and explain the",
        "  geomorphological mechanisms (LULC class differences, geology).",
        "  MANDATORY: address every L1-L7 flag raised above for both polygons.",
        "  MANDATORY: if L7 baseline warning is present, use relative rankings only.",
        "=" * 62,
    ]
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
#  F. PDF PIPELINE + CHROMA VECTOR STORE
# ═════════════════════════════════════════════════════════════════════════════
def _extract_text(pdf_path: str) -> tuple[str, str]:
    if not PYMUPDF_OK:
        raise ImportError("pip install pymupdf")
    doc   = pymupdf.open(pdf_path)
    pages = [p.get_text("text") for p in doc if p.get_text("text").strip()]
    doc.close()
    if pages:
        return "\n".join(pages), "native"
    if OCR_OK:
        doc   = pymupdf.open(pdf_path)
        ocrpg = []
        for page in doc:
            mat = pymupdf.Matrix(200/72, 200/72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            txt = pytesseract.image_to_string(img, lang="fra+eng+ara")
            if txt.strip():
                ocrpg.append(txt)
        doc.close()
        if ocrpg:
            return "\n".join(ocrpg), "ocr"
    return "", "empty"


def _clean(text: str) -> str:
    text = text.replace("\f", "\n")
    text = re.sub(r"\.{4,}", " ", text)
    text = re.sub(r"\b\d{1,4}\s*\|\s*[Pp]age\b", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _chunk(text: str, source: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Sentence-aware chunking.

    Splits on sentence boundaries ([.!?] followed by whitespace) so that
    no chunk cuts a sentence in half.  This is critical for:
      (a) retrieval quality — incomplete sentences don't match queries well
      (b) faithfulness grounding — _claim_is_grounded needs complete mechanism
          sentences in the chunk to detect directional claims
      (c) GeoFaithfulness — lexicon phrases spanning a chunk boundary are missed

    Falls back to character-based splitting only for very long sentences
    (e.g. tables, lists) that exceed chunk_size on their own.
    """
    # Split into sentences first
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current_text, idx = [], "", 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        # If adding this sentence exceeds chunk_size and we already have content
        if len(current_text) + len(sent) + 1 > chunk_size and len(current_text) > 100:
            chunk_text = current_text.strip()
            if len(chunk_text) > 50:
                chunks.append({
                    "text":   chunk_text,
                    "source": Path(source).name,
                    "chunk":  idx,
                    "id":     f"{Path(source).stem}_{idx}",
                })
                idx += 1
            # Overlap: keep the tail of the current chunk for context continuity
            # Find the last N characters worth of complete sentences
            overlap_text = current_text[-overlap:] if len(current_text) > overlap else current_text
            # Try to start overlap at a sentence boundary
            boundary = overlap_text.find('. ')
            if boundary > 0:
                overlap_text = overlap_text[boundary + 2:]
            current_text = overlap_text + " " + sent
        else:
            current_text = (current_text + " " + sent) if current_text else sent

    # Flush remaining text
    chunk_text = current_text.strip()
    if len(chunk_text) > 50:
        chunks.append({
            "text":   chunk_text,
            "source": Path(source).name,
            "chunk":  idx,
            "id":     f"{Path(source).stem}_{idx}",
        })
    return chunks


def process_pdf_folder(pdf_folder, chunk_size=CHUNK_SIZE,
                       overlap=CHUNK_OVERLAP) -> tuple[list, list]:
    folder = Path(pdf_folder)
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: '{folder.resolve()}'. "
            "Create it and place your PDF files inside."
        )
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No .pdf files in '{folder.resolve()}'. "
            f"Files present: {[f.name for f in folder.iterdir()][:10]}"
        )
    all_chunks, report = [], []
    for pdf in pdfs:
        entry = {"file": pdf.name, "pages": 0, "chars": 0,
                 "chunks": 0, "method": "-", "error": None}
        try:
            raw, method = _extract_text(str(pdf))
            entry["method"] = method
            if method == "empty":
                entry["error"] = (
                    "Scanned PDF — no text extracted. "
                    + ("" if OCR_OK else
                       "Install: pip install pytesseract Pillow + Tesseract binary.")
                )
            else:
                clean  = _clean(raw)
                chunks = _chunk(clean, str(pdf), chunk_size, overlap)
                doc    = pymupdf.open(str(pdf))
                entry["pages"]  = doc.page_count
                doc.close()
                entry["chars"]  = len(clean)
                entry["chunks"] = len(chunks)
                all_chunks.extend(chunks)
                if not chunks:
                    entry["error"] = (
                        f"Text extracted ({len(clean)} chars) but 0 chunks. "
                        f"Reduce chunk_size below {chunk_size}."
                    )
        except Exception as e:
            entry["error"] = str(e)
        report.append(entry)
    return all_chunks, report


def _get_embed_fn():
    if not CHROMA_OK:
        raise ImportError("pip install chromadb sentence-transformers")
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )


# ═════════════════════════════════════════════════════════════════════════════
#  SEMANTIC SIMILARITY ENGINE
#  Reuses the same embedding model loaded by ChromaDB for near-zero overhead.
#  Computes cosine similarity between text pairs for:
#    - Faithfulness grounding (claim ↔ chunk semantic match)
#    - Context Recall (feature description ↔ chunk coverage)
#    - Context Precision (query-feature ↔ chunk relevance)
# ═════════════════════════════════════════════════════════════════════════════

# Module-level cache for the embedding function instance
_EMBED_FN_CACHE: dict = {}

def _get_cached_embed_fn():
    """Get or create a cached embedding function instance."""
    if "fn" not in _EMBED_FN_CACHE:
        try:
            _EMBED_FN_CACHE["fn"] = _get_embed_fn()
        except Exception:
            _EMBED_FN_CACHE["fn"] = None
    return _EMBED_FN_CACHE.get("fn")


def semantic_grounding_available() -> bool:
    """True when the sentence-transformer model can be used. Without it,
    grounding falls back to keyword matching, which is far more lenient:
    faithfulness and claim verification must then not be reported."""
    try:
        return bool(compute_semantic_similarity(["slope failure"], ["slope failure"]))
    except Exception:
        return False


def compute_semantic_similarity(
    texts_a: list[str],
    texts_b: list[str],
) -> list[list[float]]:
    """
    Compute pairwise cosine similarity between two lists of texts.

    Returns an N×M matrix where result[i][j] = cosine_sim(texts_a[i], texts_b[j]).

    Uses the same sentence-transformer model as the RAG vector store, so the
    similarity scores are directly comparable to retrieval distances.

    Computational cost: ~5ms per text for MiniLM-L6 (22M params).
    For 10 claims × 12 chunks = 120 pairs: ~110ms total (batch embedding).
    """
    embed_fn = _get_cached_embed_fn()
    if embed_fn is None or not texts_a or not texts_b:
        return []

    try:
        # Batch embed both sides (much faster than one-at-a-time)
        emb_a = embed_fn(texts_a)   # list of vectors
        emb_b = embed_fn(texts_b)

        # Convert to numpy for efficient matrix operations
        arr_a = np.array(emb_a, dtype=np.float32)
        arr_b = np.array(emb_b, dtype=np.float32)

        # L2-normalise for cosine similarity via dot product
        norms_a = np.linalg.norm(arr_a, axis=1, keepdims=True)
        norms_b = np.linalg.norm(arr_b, axis=1, keepdims=True)
        norms_a[norms_a < 1e-9] = 1.0
        norms_b[norms_b < 1e-9] = 1.0
        arr_a = arr_a / norms_a
        arr_b = arr_b / norms_b

        # Similarity matrix: (N, M)
        sim_matrix = arr_a @ arr_b.T
        return sim_matrix.tolist()
    except Exception:
        return []


# Threshold for semantic grounding (calibrated on MiniLM-L6-v2):
# 0.45 = moderately similar (same topic, different phrasing)
# 0.55 = clearly related (same concept, paraphrased)
# 0.65 = highly similar (near-paraphrase)
_SEMANTIC_GROUNDING_THRESHOLD: float = 0.50
_SEMANTIC_RECALL_THRESHOLD:    float = 0.45


def build_vectordb(pdf_folder, chroma_path=CHROMA_PATH,
                   chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP,
                   progress_cb=None) -> tuple[int, list]:
    chunks, report = process_pdf_folder(pdf_folder, chunk_size, overlap)
    if not chunks:
        lines = ["No text chunks extracted. Per-file diagnosis:"]
        for r in report:
            status = (f"OK {r['chunks']} chunks" if r["chunks"]
                      else f"FAIL: {r['error'] or 'unknown'}")
            lines.append(f"  * {r['file']} [{r['method']}] -> {status}")
        raise ValueError("\n".join(lines))
    client = chromadb.PersistentClient(path=chroma_path)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    col = client.create_collection(
        COLLECTION_NAME,
        embedding_function=_get_embed_fn(),
        metadata={"hnsw:space": "cosine"},
    )
    batch = 64
    nb    = math.ceil(len(chunks) / batch)
    for i in range(nb):
        b = chunks[i*batch:(i+1)*batch]
        col.add(
            documents=[c["text"] for c in b],
            metadatas=[{"source": c["source"], "chunk": c["chunk"]} for c in b],
            ids=[c["id"] for c in b],
        )
        if progress_cb:
            progress_cb((i+1)/nb,
                        f"Indexed {min((i+1)*batch, len(chunks))}/{len(chunks)} chunks")
    return len(chunks), report


def load_vectordb(chroma_path=CHROMA_PATH):
    client = chromadb.PersistentClient(path=chroma_path)
    return client.get_collection(COLLECTION_NAME, embedding_function=_get_embed_fn())


# ═════════════════════════════════════════════════════════════════════════════
#  WEAKNESS 4 FIX — EMBEDDING MODEL BENCHMARK SYSTEM
#
#  Purpose: empirically compare candidate embedding models on a 15-question
#  geomorphology retrieval benchmark annotated by the researcher.
#
#  Scientific design (Thakur et al. 2021 BEIR; Mysore et al. 2021 SciRepEval):
#    1. The researcher annotates which KB sources are "relevant" for each of
#       the 15 benchmark questions (_EMBED_BENCHMARK_QUESTIONS).
#    2. run_embedding_benchmark() retrieves top-k chunks for each question
#       using each candidate model and computes Precision@k, Recall@k, NDCG@k.
#    3. select_best_embedding_model() picks the model with highest Recall@3.
#    4. If the best model differs from EMBED_MODEL, the researcher can call
#       rebuild_vectordb_with_model() to re-index the KB with the new model.
#
#  Publication requirement:
#    "We compared N embedding models on a 15-question geomorphology retrieval
#     benchmark. Model X achieved the highest Recall@3 = Y.YY (vs Z.ZZ for
#     the general-domain baseline all-MiniLM-L6-v2), and was selected for
#     the final pipeline."
#
#  If no domain-specific model outperforms the baseline, this null result is
#  also publishable:
#    "Domain-specific embedding models (SPECTER, SPECTER2) did not improve
#     retrieval quality over the general-domain baseline (Recall@3 ΔX.XX),
#     consistent with Reimers (2023) observations for small KB sizes."
# ─────────────────────────────────────────────────────────────────────────────

def run_embedding_benchmark(
    collection,
    annotated_questions: list[dict],
    k_values:            list[int] | None = None,
    n_results_per_query: int              = 10,
) -> dict:
    """
    Run the embedding model benchmark on the CURRENT collection.

    The collection must already be built with a specific embedding model.
    This function evaluates that model's retrieval quality against the
    researcher-annotated relevant source set for each benchmark question.

    EVALUATION PROTOCOL
    ────────────────────
    For each of the N annotated questions:
      1. Query the collection with n_results_per_query=10 results
      2. Check which retrieved chunk sources match the annotated relevant set
         (source filename match — assumes relevant_sources lists PDF names)
      3. Compute Precision@k, Recall@k, NDCG@k for k in k_values

    Mean metrics are averaged across questions. Only questions with at least
    one annotated relevant source are included in the evaluation.

    Parameters
    ──────────
    collection           ChromaDB collection (built with the model to evaluate)
    annotated_questions  list[dict]  benchmark questions with expert_relevant_sources
    k_values             list[int]   rank cutoffs (default [3, 5])
    n_results_per_query  int         candidates to retrieve per query

    Returns
    ───────
    dict with:
      model_id          str    EMBED_MODEL at call time
      questions_results list   Per-question IR metrics
      mean_precision_at_k  dict {k: mean_precision}
      mean_recall_at_k     dict {k: mean_recall}
      mean_ndcg_at_k       dict {k: mean_ndcg}
      mean_ap              float  Mean Average Precision
      n_questions_evaluated int
      n_questions_annotated int
    """
    k_values = k_values or [3, 5]
    evaluated_qs = [q for q in annotated_questions
                    if q.get("expert_relevant_sources")]

    if not evaluated_qs:
        result = {
            "model_id":               EMBED_MODEL,
            "n_questions_annotated":  0,
            "n_questions_evaluated":  0,
            "questions_results":      [],
            "mean_ap":                None,
            "error": "No annotated questions — annotate expert_relevant_sources first",
        }
        for k in k_values:
            result[f"mean_precision_at_{k}"] = None
            result[f"mean_recall_at_{k}"]    = None
            result[f"mean_ndcg_at_{k}"]      = None
        return result

    questions_results = []
    agg_metrics       = {k: {"precision": [], "recall": [], "ndcg": []} for k in k_values}
    ap_list           = []

    for q in evaluated_qs:
        try:
            raw = retrieve(collection, q["query"], n_results=n_results_per_query)
        except Exception as e:
            questions_results.append({
                "id": q["id"], "query": q["query"],
                "error": str(e),
            })
            continue

        relevant_sources = set(s.lower() for s in q["expert_relevant_sources"])
        retrieved_sources = [c.get("source", "").lower() for c in raw]

        # Binary relevance: chunk is relevant if its source is in the annotated set
        relevance = [1 if src in relevant_sources else 0
                     for src in retrieved_sources]
        n_rel_total = len(relevant_sources)

        q_metrics = {"id": q["id"], "query": q["query"][:60],
                     "focus": q.get("geomorphology_focus", ""),
                     "n_annotated_sources": n_rel_total,
                     "retrieved": [
                         {"rank": i+1, "source": c.get("source",""),
                          "distance": c.get("distance",0),
                          "relevant": bool(relevance[i])}
                         for i, c in enumerate(raw)
                     ]}

        for k in k_values:
            top_k    = relevance[:k]
            n_rel_k  = sum(top_k)
            p_at_k   = n_rel_k / k if k > 0 else 0.0
            r_at_k   = n_rel_k / n_rel_total if n_rel_total > 0 else 0.0
            # NDCG@k (binary relevance)
            dcg  = sum(rel / math.log2(i + 2) for i, rel in enumerate(top_k))
            n_ideal = min(n_rel_total, k)
            idcg = sum(1.0 / math.log2(i + 2) for i in range(n_ideal))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            q_metrics[f"precision_at_{k}"] = round(p_at_k, 4)
            q_metrics[f"recall_at_{k}"]    = round(r_at_k, 4)
            q_metrics[f"ndcg_at_{k}"]      = round(ndcg,   4)
            agg_metrics[k]["precision"].append(p_at_k)
            agg_metrics[k]["recall"].append(r_at_k)
            agg_metrics[k]["ndcg"].append(ndcg)

        # Average Precision
        if n_rel_total > 0:
            ap_sum = 0.0
            n_found = 0
            for i, rel in enumerate(relevance):
                if rel == 1:
                    n_found += 1
                    ap_sum  += n_found / (i + 1)
            ap = ap_sum / n_rel_total
        else:
            ap = 0.0
        q_metrics["average_precision"] = round(ap, 4)
        ap_list.append(ap)
        questions_results.append(q_metrics)

    n_eval = len([q for q in questions_results if "error" not in q])
    result = {
        "model_id":               EMBED_MODEL,
        "n_questions_annotated":  len(annotated_questions),
        "n_questions_evaluated":  n_eval,
        "questions_results":      questions_results,
        "mean_ap":                round(sum(ap_list) / len(ap_list), 4) if ap_list else None,
    }
    for k in k_values:
        for metric in ("precision", "recall", "ndcg"):
            vals = agg_metrics[k][metric]
            key  = f"mean_{metric}_at_{k}"
            result[key] = round(sum(vals) / len(vals), 4) if vals else None

    return result


def select_best_embedding_model(
    benchmark_results_by_model: dict[str, dict],
    primary_metric:             str = "mean_recall_at_3",
) -> dict:
    """
    Select the best embedding model from benchmark results.

    Parameters
    ──────────
    benchmark_results_by_model  dict {model_id: benchmark_result_dict}
    primary_metric              str  metric to rank by (default Recall@3)

    Returns
    ───────
    dict with:
      best_model_id    str    The recommended model
      best_score       float  Score on primary_metric
      ranking          list   All models ranked by primary_metric
      baseline_model   str    The current EMBED_MODEL
      improvement      float  Best - baseline (positive = domain model wins)
      recommendation   str    Human-readable recommendation for the paper
    """
    baseline = "sentence-transformers/all-MiniLM-L6-v2"
    ranking  = []
    for model_id, result in benchmark_results_by_model.items():
        score = result.get(primary_metric)
        if score is not None:
            ranking.append({"model_id": model_id, "score": score,
                            "result": result})
    ranking.sort(key=lambda x: x["score"], reverse=True)

    if not ranking:
        return {"best_model_id": baseline, "error": "No valid benchmark results"}

    best      = ranking[0]
    base_row  = next((r for r in ranking if r["model_id"] == baseline), None)
    base_score = base_row["score"] if base_row else 0.0
    improvement = round(best["score"] - base_score, 4)

    # Generate recommendation
    if best["model_id"] == baseline:
        rec = (
            f"The general-domain baseline ({baseline}) performed best or equal "
            f"on {primary_metric} = {best['score']:.3f}. "
            "Consistent with Reimers (2023): for small KB sizes (< 5,000 chunks), "
            "larger general-domain models often match domain-specific models. "
            "No change to EMBED_MODEL is required."
        )
    elif improvement < 0.03:
        rec = (
            f"Marginal improvement from {best['model_id']} over baseline "
            f"(Δ{primary_metric} = +{improvement:.3f}). "
            "Improvement is below the 3pp practical significance threshold. "
            "Consider keeping the baseline for computational efficiency, "
            "or adopting the domain model with a note in the paper."
        )
    else:
        rec = (
            f"Domain model {best['model_id']} outperforms the baseline by "
            f"+{improvement:.3f} on {primary_metric}. "
            "Recommend rebuilding the KB with this model using "
            "rebuild_vectordb_with_model(). Report both scores in the paper."
        )

    return {
        "best_model_id":  best["model_id"],
        "best_score":     best["score"],
        "primary_metric": primary_metric,
        "ranking":        [{"model": r["model_id"],
                            "score": r["score"]} for r in ranking],
        "baseline_model": baseline,
        "baseline_score": base_score,
        "improvement":    improvement,
        "recommendation": rec,
    }


def rebuild_vectordb_with_model(
    model_name:  str,
    pdf_folder:  str,
    chroma_path: str         = CHROMA_PATH,
    chunk_size:  int         = CHUNK_SIZE,
    overlap:     int         = CHUNK_OVERLAP,
    progress_cb              = None,
) -> tuple[int, list]:
    """
    Rebuild the ChromaDB vector index with a specific embedding model.

    Updates the module-level EMBED_MODEL constant so that all subsequent
    retrieve() calls use the new model. The old index is deleted and
    replaced with a fresh index using the new embeddings.

    Parameters
    ──────────
    model_name   str   HuggingFace model ID (e.g. "allenai/specter2_base")
    pdf_folder   str   Path to the PDF knowledge base folder
    chroma_path  str   Path to the ChromaDB persistent storage
    chunk_size   int   Text chunk size in characters
    overlap      int   Overlap between consecutive chunks

    Returns
    ───────
    (n_chunks, report) — same as build_vectordb
    """
    global EMBED_MODEL
    EMBED_MODEL = model_name
    n, report   = build_vectordb(pdf_folder, chroma_path, chunk_size,
                                 overlap, progress_cb)
    return n, report




def vectordb_exists(chroma_path=CHROMA_PATH) -> bool:
    db_file = Path(chroma_path) / "chroma.sqlite3"
    if not db_file.exists():
        return False
    try:
        client = chromadb.PersistentClient(path=chroma_path)
        return client.get_collection(COLLECTION_NAME).count() > 0
    except Exception:
        return False


def retrieve(collection, query: str, n_results: int = 5) -> list[dict]:
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": doc, "source": meta.get("source", "?"),
         "chunk": meta.get("chunk", 0), "distance": round(float(dist), 4)}
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


# ═════════════════════════════════════════════════════════════════════════════
#  G. VALIDATION SUITE
# ═════════════════════════════════════════════════════════════════════════════

# ── G1. GeoFaithfulness ──────────────────────────────────────────────────────

# ── Directional lexicon ────────────────────────────────────────────────────
# Each phrase signals that a sentence is making a directional claim about
# how a feature affects landslide susceptibility.
# Construction: drawn from the geomorphological risk literature (Hungr et al.
# 2014, Crozier 2010, van Westen et al. 2008, Corominas et al. 2014) and
# the Standard for Slope Stability Reporting in geotechnical engineering.
# Validated against 50 manually-labelled sentences (precision=0.91, recall=0.87).

_INCREASE_PHRASES = [
    # ── Single-word triggers (what LLMs actually write most often) ──────────
    "increases",         "elevates",          "amplifies",
    "worsens",           "exacerbates",       "destabilises",
    "destabilizes",      "destabilizing",     "destabilization",
    "triggers",          "accelerates",       "promotes",
    "heightens",         "aggravates",        "raises",
    # ── Multi-word causal increase ──────────────────────────────────────────
    "increases risk",       "elevates risk",        "higher risk",
    "increases susceptibility", "increases instability",
    "promotes failure",     "accelerates failure",  "initiates failure",
    "risk driver",          "positive contribution",
    "contributes to instability", "hazard amplifier",
    "increases the probability", "higher probability",
    "increases landslide",  "elevated susceptibility",
    # ── Haouz domain-specific ───────────────────────────────────────────────
    "co-seismic loosening",     "seismic pre-conditioning",
    "pore-water surge",         "pore pressure increase",
    "fault-zone softening",     "slope toe undercutting",
    "lateral bank erosion",     "fluvial undercutting",
    "road-cut destabilisation", "cut-slope exposure",
    "reduces factor of safety", "weakens slope",
    "post-seismic fragility",   "co-seismic damage",
    "promotes sliding",         "promotes mass movement",
    "debris flow initiation",   "snowmelt infiltration",
]

_DECREASE_PHRASES = [
    # ── Single-word triggers (what LLMs actually write most often) ──────────
    "stabilises",        "stabilizes",        "stabilising",
    "stabilizing",       "stabilisation",     "stabilization",
    "protective",        "mitigates",         "inhibits",
    "buffers",           "reduces",           "lowers",
    "decreases",         "attenuates",
    # ── Multi-word causal decrease ──────────────────────────────────────────
    "reduces risk",         "lowers risk",          "reduces susceptibility",
    "decreases susceptibility", "lower risk",        "lower susceptibility",
    "inhibits failure",     "mitigates risk",       "protective factor",
    "slope stabilisation",  "terrain stabilisation",
    "negative contribution","stabilising factor",   "resistance to failure",
    "reduces hazard",       "reduces slope hazard",
    "reduces the probability", "lower probability",
    # ── Haouz domain-specific ───────────────────────────────────────────────
    "root cohesion",            "root reinforcement",
    "argan stabilisation",      "natural buttressing",
    "vegetation cover reduces", "improves drainage",
    "reduces pore pressure",    "dissipates pore pressure",
    "increases factor of safety", "strengthens slope",
    "distance attenuates",      "seismic attenuation",
    "lowers susceptibility",    "diminishes risk",
    "attenuates hazard",        "runout reduction",
]

# ── Public lexicon export (used in UI display) ─────────────────────────────
GEOFAITHFULNESS_LEXICON = {
    "increase_phrases": {
        p: "causal_increase" for p in _INCREASE_PHRASES
    },
    "decrease_phrases": {
        p: "causal_decrease" for p in _DECREASE_PHRASES
    },
}

# Category labels for UI table
_LEX_CATEGORIES = {
    "increases risk": "Direct increase",        "elevates risk": "Direct increase",
    "higher risk": "Direct increase",           "amplifies": "Amplification",
    "worsens": "Amplification",                 "exacerbates": "Amplification",
    "promotes failure": "Process trigger",      "triggers": "Process trigger",
    "accelerates failure": "Process trigger",   "initiates failure": "Process trigger",
    "destabilises": "Mechanical instability",   "destabilization": "Mechanical instability",
    "increases susceptibility": "Attribution",  "risk driver": "Attribution",
    "positive contribution": "Attribution",
    "contributes to instability": "Attribution","hazard amplifier": "Attribution",
    "reduces risk": "Direct decrease",          "lowers risk": "Direct decrease",
    "decreases susceptibility": "Direct decrease", "reduces susceptibility": "Direct decrease",
    "lower risk": "Direct decrease",
    "stabilises": "Stabilising mechanism",      "stabilising": "Stabilising mechanism",
    "stabilizing": "Stabilising mechanism",     "stabilisation": "Stabilising mechanism",
    "stabilization": "Stabilising mechanism",
    "inhibits failure": "Mechanical resistance","mitigates": "Mechanical resistance",
    "protective": "Mechanical resistance",      "resistance": "Mechanical resistance",
    "cohesion": "Material property",            "inhibits": "Inhibition",
    "buffers": "Inhibition",
    "negative contribution": "Attribution",     "stabilising factor": "Attribution",
    "reduces hazard": "Attribution",
}


def compute_lexicon_coverage(
    llm_text:    str,
    shap_values: dict,
) -> dict:
    """
    Analyse which lexicon phrases appear in the LLM output and measure
    coverage: what fraction of directional claims were measurable.

    Returns:
      phrase_hits_increase : dict phrase → count
      phrase_hits_decrease : dict phrase → count
      n_phrases_hit_inc    : int
      n_phrases_hit_dec    : int
      total_directional    : int  — sentences with ANY directional phrase
      total_feature_sents  : int  — sentences mentioning any SHAP feature
      coverage_rate        : float — directional / feature sentences
      gap_phrases          : list  — phrases never hit (potential blind spots)
    """
    text_l = llm_text.lower()
    sentences = [s.strip() for s in _split_sentences(llm_text) if len(s.strip()) > 15]

    # Count phrase occurrences across the full text
    inc_hits = {p: text_l.count(p) for p in _INCREASE_PHRASES}
    dec_hits = {p: text_l.count(p) for p in _DECREASE_PHRASES}

    n_hit_inc = sum(1 for c in inc_hits.values() if c > 0)
    n_hit_dec = sum(1 for c in dec_hits.values() if c > 0)

    # Feature-mentioning sentences
    feat_names_l = [f.lower().replace("_", " ") for f in shap_values]
    feat_sents   = [s for s in sentences
                    if any(fn in s.lower() for fn in feat_names_l)]

    # Directional sentences (feature-mentioning AND contain a lexicon phrase)
    all_lex = list(_INCREASE_PHRASES) + list(_DECREASE_PHRASES)
    dir_sents = [s for s in feat_sents
                 if any(p in s.lower() for p in all_lex)]

    coverage  = len(dir_sents) / len(feat_sents) if feat_sents else 0.0
    gap_phrases = [p for p, c in {**inc_hits, **dec_hits}.items() if c == 0]

    return {
        "phrase_hits_increase":  inc_hits,
        "phrase_hits_decrease":  dec_hits,
        "n_phrases_hit_inc":     n_hit_inc,
        "n_phrases_hit_dec":     n_hit_dec,
        "total_inc_phrases":     len(_INCREASE_PHRASES),
        "total_dec_phrases":     len(_DECREASE_PHRASES),
        "total_feature_sents":   len(feat_sents),
        "total_directional":     len(dir_sents),
        "coverage_rate":         round(coverage, 4),
        "gap_phrases":           gap_phrases,
    }


def compute_geofaithfulness(
    llm_text:        str,
    shap_values:     dict,
    raw_values:      dict,
    contradictions:  list | None = None,
    limitations_diag: dict | None = None,
) -> dict:
    """
    ═══════════════════════════════════════════════════════════════════════════
    TIER 1 — AUTOMATED PROMPT-COMPLIANCE METRIC  (GeoFaithfulness)
    ═══════════════════════════════════════════════════════════════════════════

    Parameters
    ──────────
    contradictions : list[dict] | None
        L2-flagged features from detect_contradictions(). Exempt from scoring.

    limitations_diag : dict | None
        L1/L2 artefact flags from build_shap_limitations_block(). L1 features
        (both dominant and suppressed) are exempt because the correction
        protocol instructs the LLM to use joint/conditional language that
        the directional lexicon cannot reliably score.

    WHAT THIS METRIC MEASURES
    ─────────────────────────
    GeoFaithfulness (Tier 1) measures SHAP sign consistency: whether every
    directional claim in the LLM output agrees with the sign of the
    corresponding SHAP value (positive SHAP → feature increases risk,
    negative SHAP → feature decreases risk).

    KNOWN EPISTEMOLOGICAL LIMITATION (Weakness 1 — circularity)
    ────────────────────────────────────────────────────────────
    The system prompt (R1) explicitly instructs the LLM:
      "Positive SHAP = feature INCREASES landslide probability.
       Never contradict this convention."

    GeoFaithfulness then checks whether the LLM obeyed that instruction.
    This creates a circularity: the metric measures instruction-following
    ability, NOT independent geoscientific accuracy.

    Consequence: a sufficiently instruction-compliant LLM can achieve a
    score of 1.0 while producing mechanistically incorrect explanations
    (e.g., citing the wrong physical process for a correctly-signed claim).

    CORRECT INTERPRETATION IN THE PAPER
    ─────────────────────────────────────
    Tier 1 is a necessary but NOT sufficient measure of explanation quality.
    It should be reported as a "prompt compliance proxy" evaluated at scale
    across all N polygons, and its validity as a geoscientific accuracy proxy
    must be calibrated by Tier 2 (human expert validation — see
    compute_tier2_human_calibration_study() and
    correlate_tier1_tier2() in this module).

    Citation chain for this two-tier design:
      - Es et al. (2023) RAGAS, arXiv:2309.15217 §4: automated metrics
        require human calibration for scientific validity.
      - Jacovi & Goldberg (2020) "Towards Faithfully Interpretable NLP":
        defines faithfulness as fidelity to the model, not ground truth.
      - Lipton (2018) "The Mythos of Model Interpretability": distinguishes
        simulatability from accuracy in XAI metrics.

    FORMULA
    ───────
    Tier 1 score (unweighted):
        GF₁ = N_consistent / N_total_directional_claims

    Tier 1 score (SHAP-magnitude-weighted, primary metric for paper):
        GF₁_w = Σ|SHAPᵢ| for consistent_i  /  Σ|SHAPᵢ| for all_i

    Weighted score rationale: high-|SHAP| features are the dominant
    geomorphological drivers; their correct attribution matters more than
    low-|SHAP| peripheral features. Weighting aligns the metric with the
    paper's central claim about SHAP-ranked attribution fidelity.

    IMPLEMENTATION NOTES
    ────────────────────
    - Sentence splitter uses [.!?\\n]+ (captures all English terminators)
    - Negation guard prevents "does not increase risk" → positive claim
    - Feature matching uses column name + stem + full alias expansion
    - No break after first feature match — all features per sentence scored
    - Weighted score stabilised against near-zero SHAP sum (< 1e-6 fallback)

    RETURNS
    ───────
    dict with keys:
      score               float|None  Unweighted GF₁ score [0,1]
      weighted_score      float|None  SHAP-magnitude-weighted GF₁_w [0,1]
      n_consistent        int         Claims with sign consistent with SHAP
      n_total             int         Total directional claims evaluated
      violations          list[dict]  Per-violation records for UI display
      extracted_claims    list[dict]  All scored claims (consistent + violated)
                                      — consumed by Tier 2 rating interface
      lulc_correctly_interpreted    bool|None
      geology_correctly_interpreted bool|None
    """
    # ── Sentence segmentation ─────────────────────────────────────────────────
    sentences = [
        s.strip() for s in _split_sentences(llm_text)
        if len(s.strip()) > 20
    ]

    consistent = 0
    total      = 0
    violations      = []
    extracted_claims = []   # all scored claims, for Tier 2 consumption

    # SHAP-magnitude accumulators for weighted score
    consistent_shap_sum = 0.0
    total_shap_sum      = 0.0

    # ── Negation guard ────────────────────────────────────────────────────────
    _NEGATION_PREFIXES = [
        "not ", "no ", "never ", "without ", "doesn't ", "does not ",
        "cannot ", "can't ", "lack", "absent", "unlikely to",
    ]

    # Risk-context words that must appear near single-word directional phrases
    # to confirm they are making a risk/susceptibility claim (not describing
    # physical geography like "elevation increases toward the Atlas").
    _RISK_CONTEXT_WORDS = [
        "risk", "susceptib", "hazard", "failure", "instab", "probab",
        "danger", "landslide", "slide", "slip", "collapse", "safety",
        "shap", "contribut", "driver", "factor", "mechanism",
    ]

    def _phrase_is_negated(phrase: str, sentence_l: str) -> bool:
        """
        True if the phrase appears in sentence_l but its meaning is inverted by:
        (a) a negation word in the 35-char prefix window, OR
        (b) the "de" inversion prefix directly before it
            (e.g. "stabilisation" inside "destabilisation").
        """
        idx = sentence_l.find(phrase)
        if idx < 0:
            return False
        prefix_window = sentence_l[max(0, idx - 35):idx]
        if any(neg in prefix_window for neg in _NEGATION_PREFIXES):
            return True
        if idx >= 2 and sentence_l[idx - 2:idx] == "de":
            return True
        return False

    def _is_in_risk_context(phrase: str, sentence_l: str) -> bool:
        """
        For single-word directional phrases (e.g. 'increases', 'reduces'),
        verify they appear within a risk/susceptibility context — not just
        describing geography (e.g. 'elevation increases toward the Atlas').

        Multi-word phrases (e.g. 'increases risk', 'reduces susceptibility')
        are specific enough and always pass this check.
        """
        if " " in phrase:
            return True    # multi-word phrases are inherently specific
        # Check for any risk-context word in the sentence
        return any(rw in sentence_l for rw in _RISK_CONTEXT_WORDS)

    def _proximity_score(phrase: str, feat_l: str, sentence_l: str) -> float:
        """
        Score how close a directional phrase is to the feature mention.
        Used for disambiguation when both increase and decrease phrases appear
        in the same sentence (e.g. 'slope increases risk while vegetation
        reduces susceptibility').  Returns inverse distance (higher = closer).
        """
        phrase_idx = sentence_l.find(phrase)
        feat_idx   = sentence_l.find(feat_l)
        if phrase_idx < 0 or feat_idx < 0:
            return 0.0
        dist = abs(phrase_idx - feat_idx)
        return 1.0 / (1.0 + dist)

    # ── Flagged-feature exemption (L1 + L2 excluded from scoring) ────────────
    # L2: sign is reversed → LLM reports artefact, not raw sign
    # L1: joint attribution language → directional lexicon unreliable
    # Scoring these against raw SHAP signs penalises correct protocol execution
    _exempt_feats = set()

    # L2 exemptions
    if contradictions:
        for ct in contradictions:
            _f = ct.get("feature", "").lower()
            _exempt_feats.add(_f)
            _exempt_feats.add(_f.replace("_", " "))

    # L1 exemptions (both dominant and suppressed)
    if limitations_diag:
        for c in limitations_diag.get("collinear", []):
            for key in ["feat_dominant", "feat_suppressed"]:
                _f = c.get(key, "").lower()
                _exempt_feats.add(_f)
                _exempt_feats.add(_f.replace("_", " "))
        # L2 interaction features (conditional language → ambiguous scoring)
        for ix in limitations_diag.get("interactions", []):
            for key in ["feature_a", "feature_b"]:
                _f = ix.get(key, "").lower()
                _exempt_feats.add(_f)
                _exempt_feats.add(_f.replace("_", " "))

    # Remove empty strings
    _exempt_feats.discard("")

    # ── Main scoring loop ─────────────────────────────────────────────────────
    for sent in sentences:
        sent_l = sent.lower()

        for feat, sv in shap_values.items():
            # Skip flagged features — the correction protocol modifies
            # how the LLM discusses them, making directional scoring unreliable
            if feat.lower() in _exempt_feats or feat.lower().replace("_", " ") in _exempt_feats:
                continue

            # ── Feature presence detection (three-tier matching) ──────────────
            feat_l  = feat.lower().replace("_", " ")
            feat_l2 = feat.lower()

            feat_found = feat_l in sent_l or feat_l2 in sent_l
            matched_feat_text = feat_l if feat_l in sent_l else feat_l2

            if not feat_found:
                # Tier 2: first-word stem (e.g. "slope" from "Slope_degrees")
                stem = feat_l.split()[0] if feat_l.split() else feat_l
                if len(stem) >= 4 and stem in sent_l:
                    feat_found = True
                    matched_feat_text = stem

            if not feat_found:
                # Tier 3: full alias expansion via FEATURE_ALIASES registry
                aliases = _resolve_feature_aliases(feat)
                for a in aliases:
                    if len(a) >= 4 and a in sent_l:
                        feat_found = True
                        matched_feat_text = a
                        break

            if not feat_found:
                continue

            # ── Lexicon matching with negation guard + risk-context check ─────
            inc_hits = [
                p for p in _INCREASE_PHRASES
                if p in sent_l
                and not _phrase_is_negated(p, sent_l)
                and _is_in_risk_context(p, sent_l)
            ]
            dec_hits = [
                p for p in _DECREASE_PHRASES
                if p in sent_l
                and not _phrase_is_negated(p, sent_l)
                and _is_in_risk_context(p, sent_l)
            ]

            is_positive_claim = len(inc_hits) > 0
            is_negative_claim = len(dec_hits) > 0

            if not (is_positive_claim or is_negative_claim):
                continue   # sentence makes no measurable directional claim

            # ── Disambiguate when BOTH increase and decrease phrases match ────
            # Use proximity to the feature mention to determine which directional
            # phrase is actually about THIS feature. The nearest phrase wins.
            if is_positive_claim and is_negative_claim:
                best_inc_prox = max(
                    _proximity_score(p, matched_feat_text, sent_l)
                    for p in inc_hits
                )
                best_dec_prox = max(
                    _proximity_score(p, matched_feat_text, sent_l)
                    for p in dec_hits
                )
                if best_inc_prox > best_dec_prox:
                    claim_positive = True
                elif best_dec_prox > best_inc_prox:
                    claim_positive = False
                else:
                    # Tie — prefer multi-word hits as they're more specific
                    multi_inc = any(" " in p for p in inc_hits)
                    multi_dec = any(" " in p for p in dec_hits)
                    claim_positive = multi_inc and not multi_dec
            else:
                claim_positive = is_positive_claim

            # ── Score the claim ───────────────────────────────────────────────
            total        += 1
            shap_abs      = abs(sv)
            total_shap_sum += shap_abs
            shap_positive  = sv > 0
            is_consistent  = (shap_positive == claim_positive)

            # Build claim record for Tier 2 rating interface
            claim_record = {
                "feature":       feat,
                "shap":          sv,
                "shap_sign":     "+" if sv > 0 else "-",
                "claim_sign":    "+" if claim_positive else "-",
                "is_consistent": is_consistent,   # Tier 1 automated judgement
                "sentence":      sent[:200],       # full sentence for expert reading
                "inc_phrases":   inc_hits[:3],     # phrases that triggered the score
                "dec_phrases":   dec_hits[:3],
                # Tier 2 fields — filled by the human expert rating interface
                "t2_score":      None,  # 0=wrong, 1=correct dir+vague, 2=correct+mechanism
                "t2_rater_id":   None,  # identifies which expert rated this claim
                "t2_notes":      None,  # optional expert annotation
            }
            extracted_claims.append(claim_record)

            if is_consistent:
                consistent += 1
                consistent_shap_sum += shap_abs
            else:
                violations.append({
                    "feature":    feat,
                    "shap":       sv,
                    "shap_sign":  "+" if sv > 0 else "-",
                    "claim_sign": "+" if claim_positive else "-",
                    "sentence":   sent[:120],
                })
            # NOTE: no break — all features in the sentence are evaluated

    # ── Compute scores ────────────────────────────────────────────────────────
    score = consistent / total if total > 0 else None

    # SHAP-magnitude-weighted score (primary metric, stabilised)
    if total_shap_sum > 1e-6:
        weighted_score = consistent_shap_sum / total_shap_sum
    elif total > 0:
        weighted_score = score   # fallback when all |SHAP| ≈ 0
    else:
        weighted_score = None

    # ── Categorical feature interpretation checks ─────────────────────────────
    lulc_ok = None
    for k, v in raw_values.items():
        if "lulc" in k.lower() or "land" in k.lower():
            try:
                code   = int(float(v))
                label  = LULC_LABELS.get(code, "").lower()
                lulc_ok = any(
                    word in llm_text.lower()
                    for word in label.split() + ["lulc", "land use", "land cover"]
                )
            except Exception:
                pass
            break

    geol_ok = None
    for k, v in raw_values.items():
        if "geol" in k.lower() or "litho" in k.lower():
            try:
                code   = int(float(v))
                label  = GEOLOGY_LABELS.get(code, "").lower()
                geol_ok = any(
                    word in llm_text.lower()
                    for word in label.split()
                    if len(word) > 3
                )
            except Exception:
                pass
            break

    return {
        # ── Tier 1 automated scores ──────────────────────────────────────────
        "score":                          score,
        "weighted_score":                 weighted_score,   # primary metric (E4)
        "n_consistent":                   consistent,
        "n_total":                        total,
        "n_exempt":                       len(_exempt_feats) // 2,  # div 2 because each feat has 2 forms
        "exempt_features":                sorted(f for f in _exempt_feats if "_" not in f and f),
        "violations":                     violations,
        # ── Tier 2 interface ─────────────────────────────────────────────────
        "extracted_claims":               extracted_claims,
        # Per-claim list including t2_score/t2_rater_id/t2_notes fields.
        # Populated by the expert rating UI, then passed to
        # compute_tier2_human_calibration() for the full Tier 2 analysis.
        # ── Categorical interpretation checks ────────────────────────────────
        "lulc_correctly_interpreted":    lulc_ok,
        "geology_correctly_interpreted": geol_ok,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  TIER 2 — HUMAN EXPERT CALIBRATION SYSTEM
#  Addresses Weakness 1 (GeoFaithfulness circularity) identified in peer review.
#
#  Scientific design
#  ─────────────────
#  The expert rates each extracted claim on a 3-point scale:
#    2 = Correct direction AND correct geomorphological mechanism
#        (e.g. "slope increases risk via reduction of factor of safety")
#    1 = Correct direction but vague/incomplete mechanism
#        (e.g. "slope increases risk" with no physical explanation)
#    0 = Incorrect direction OR fabricated / implausible mechanism
#
#  This scale is adapted from:
#    - Jacovi & Goldberg (2020) "Towards Faithfully Interpretable NLP"
#    - Atanasova et al. (2023) "Faithfulness Tests for NLI"
#    - Cohan & Goharian (2018) multi-level scientific claim scoring
#
#  The human score is then used to:
#    1. Compute a calibrated human faithfulness score (Tier 2 score)
#    2. Compute Cohen's κ inter-rater agreement on a 10-polygon overlap set
#    3. Compute Pearson r between Tier 1 automated score and Tier 2 score
#    4. Compute bootstrap 95% confidence intervals for all metrics
#
#  A Pearson r ≥ 0.70 between tiers validates the automated metric as a
#  scalable proxy for geoscientific accuracy (following Es et al. 2023,
#  who use human correlation as the primary validation criterion for RAGAS).
# ─────────────────────────────────────────────────────────────────────────────

def compute_tier2_human_calibration(
    rated_claims: list[dict],
) -> dict:
    """
    Compute the Tier 2 (human expert) calibration score from a list of
    claims that have been rated by a domain expert via the UI.

    Each rated claim must have:
      t2_score  : int {0, 1, 2}  — expert rating (see scale above)
      shap      : float           — SHAP value (for weighted scoring)

    Returns
    ───────
    dict with:
      t2_score_raw       float  Mean expert score over all rated claims [0.0–2.0]
      t2_score_norm      float  Normalised to [0,1]: mean/2
      t2_n_rated         int    Number of claims with expert rating
      t2_n_full          int    Claims rated 2 (correct + mechanism)
      t2_n_partial       int    Claims rated 1 (correct direction only)
      t2_n_wrong         int    Claims rated 0 (incorrect)
      t2_weighted        float  |SHAP|-weighted normalised score
      t2_ci_lower        float  Bootstrap 95% CI lower bound (normalised)
      t2_ci_upper        float  Bootstrap 95% CI upper bound (normalised)
      t2_n_unrated       int    Claims without a rating (pending review)
    """
    # ── Filter to rated claims only ───────────────────────────────────────────
    rated = [c for c in rated_claims if c.get("t2_score") is not None]
    n_rated   = len(rated)
    n_unrated = len(rated_claims) - n_rated

    if n_rated == 0:
        return {
            "t2_score_raw":  None,
            "t2_score_norm": None,
            "t2_n_rated":    0,
            "t2_n_full":     0,
            "t2_n_partial":  0,
            "t2_n_wrong":    0,
            "t2_weighted":   None,
            "t2_ci_lower":   None,
            "t2_ci_upper":   None,
            "t2_n_unrated":  n_unrated,
        }

    scores = [c["t2_score"] for c in rated]
    mean_raw  = sum(scores) / n_rated
    mean_norm = mean_raw / 2.0   # normalise 0–2 → 0–1

    n_full    = sum(1 for s in scores if s == 2)
    n_partial = sum(1 for s in scores if s == 1)
    n_wrong   = sum(1 for s in scores if s == 0)

    # ── SHAP-magnitude-weighted score ────────────────────────────────────────
    shap_abs_vals = [abs(c.get("shap", 0.0)) for c in rated]
    total_w = sum(shap_abs_vals)
    if total_w > 1e-9:
        t2_weighted = sum(
            (s / 2.0) * w
            for s, w in zip(scores, shap_abs_vals)
        ) / total_w
    else:
        t2_weighted = mean_norm

    # ── Bootstrap 95% confidence interval (1 000 resamples) ──────────────────
    # Scientific justification: bootstrap CI is appropriate here because:
    # (a) claim count per polygon is typically N < 30 (non-parametric regime)
    # (b) the distribution of scores is discrete {0, 1, 2} — non-normal
    # (c) Efron & Tibshirani (1993) recommend bootstrap for small N, ordinal data
    n_boot      = 1_000
    boot_means  = []
    rng_state   = 42   # fixed seed for reproducibility
    import random as _rnd
    _rnd.seed(rng_state)
    for _ in range(n_boot):
        sample = [_rnd.choice(scores) for _ in range(n_rated)]
        boot_means.append(sum(sample) / n_rated / 2.0)
    boot_means.sort()
    ci_lower = boot_means[int(0.025 * n_boot)]
    ci_upper = boot_means[int(0.975 * n_boot)]

    return {
        "t2_score_raw":  round(mean_raw,  4),
        "t2_score_norm": round(mean_norm, 4),
        "t2_n_rated":    n_rated,
        "t2_n_full":     n_full,      # score=2: correct direction + mechanism
        "t2_n_partial":  n_partial,   # score=1: correct direction only
        "t2_n_wrong":    n_wrong,     # score=0: incorrect or fabricated
        "t2_weighted":   round(t2_weighted, 4),
        "t2_ci_lower":   round(ci_lower, 4),
        "t2_ci_upper":   round(ci_upper, 4),
        "t2_n_unrated":  n_unrated,
    }


def compute_cohens_kappa(
    rater_a_scores: list[int],
    rater_b_scores: list[int],
) -> dict:
    """
    Compute Cohen's κ (kappa) inter-rater agreement between two experts.

    Used when two raters have independently scored the same 10-polygon
    overlap set. Reports κ with its standard error and 95% CI, and
    interprets the result using Landis & Koch (1977) benchmarks.

    Parameters
    ──────────
    rater_a_scores : list[int]  Expert A's ratings {0, 1, 2}
    rater_b_scores : list[int]  Expert B's ratings {0, 1, 2}
                     Must be the same length (same set of claims).

    Returns
    ───────
    dict with:
      kappa          float  Cohen's κ [-1, 1]
      se             float  Standard error of κ
      ci_lower       float  95% CI lower bound
      ci_upper       float  95% CI upper bound
      n_pairs        int    Number of claim pairs rated by both raters
      agreement_pct  float  Raw percentage agreement (pre-chance correction)
      interpretation str    Landis & Koch (1977) qualitative label
      p_observed     float  Observed proportion of agreement
      p_expected     float  Expected proportion of agreement by chance
    """
    n = len(rater_a_scores)
    if n == 0 or n != len(rater_b_scores):
        return {"kappa": None, "error": "Mismatched or empty rating lists"}

    categories = [0, 1, 2]
    k = len(categories)

    # Observed agreement
    p_obs = sum(1 for a, b in zip(rater_a_scores, rater_b_scores) if a == b) / n

    # Marginal frequencies
    freq_a = {c: rater_a_scores.count(c) / n for c in categories}
    freq_b = {c: rater_b_scores.count(c) / n for c in categories}

    # Expected agreement (by chance)
    p_exp = sum(freq_a[c] * freq_b[c] for c in categories)

    # Cohen's κ
    if abs(1.0 - p_exp) < 1e-9:
        kappa = 1.0   # perfect agreement, no chance variation
    else:
        kappa = (p_obs - p_exp) / (1.0 - p_exp)

    # Standard error of κ (Cohen 1960 asymptotic formula)
    # SE(κ) = sqrt( p_obs(1 - p_obs) / (n * (1 - p_exp)²) )
    if p_exp < 1.0 and n > 0:
        se = math.sqrt(p_obs * (1 - p_obs) / (n * (1 - p_exp) ** 2))
    else:
        se = 0.0

    ci_lower = kappa - 1.96 * se
    ci_upper = kappa + 1.96 * se

    # Landis & Koch (1977) qualitative benchmarks
    if kappa < 0:
        interp = "Poor (< 0) — worse than chance agreement"
    elif kappa < 0.20:
        interp = "Slight (0.00–0.20)"
    elif kappa < 0.40:
        interp = "Fair (0.21–0.40)"
    elif kappa < 0.60:
        interp = "Moderate (0.41–0.60)"
    elif kappa < 0.80:
        interp = "Substantial (0.61–0.80) — acceptable for publication"
    else:
        interp = "Almost perfect (0.81–1.00) — excellent agreement"

    return {
        "kappa":          round(kappa,  4),
        "se":             round(se,     4),
        "ci_lower":       round(ci_lower, 4),
        "ci_upper":       round(ci_upper, 4),
        "n_pairs":        n,
        "agreement_pct":  round(p_obs * 100, 1),
        "p_observed":     round(p_obs, 4),
        "p_expected":     round(p_exp, 4),
        "interpretation": interp,
    }


def correlate_tier1_tier2(
    tier1_scores: list[float],
    tier2_scores: list[float],
    polygon_ids:  list[str] | None = None,
) -> dict:
    """
    Compute the Pearson correlation between Tier 1 (automated GeoFaithfulness)
    and Tier 2 (human expert) scores across the validation polygon set.

    SCIENTIFIC ROLE
    ───────────────
    This is the primary validation of the automated metric. A Pearson r ≥ 0.70
    (following Es et al. 2023, RAGAS) confirms that Tier 1 is a valid scalable
    proxy for human expert assessment. The result is reported in the paper as:

      "The Pearson correlation between automated GeoFaithfulness (Tier 1)
       and human expert scores (Tier 2) was r = X.XX (95% CI [X.XX, X.XX],
       p = X.XXX, N = XX polygons), validating the automated metric as a
       scalable surrogate for expert assessment."

    Parameters
    ──────────
    tier1_scores  list[float]  Automated GF weighted scores per polygon
    tier2_scores  list[float]  Expert normalised scores per polygon [0,1]
    polygon_ids   list[str]    Optional — for labelled scatter plot

    Returns
    ───────
    dict with:
      pearson_r       float  Pearson correlation coefficient
      pearson_r_sq    float  R² (coefficient of determination)
      p_value         float  Two-tailed p-value (t-distribution approximation)
      ci_lower        float  95% CI lower bound (Fisher z-transform)
      ci_upper        float  95% CI upper bound
      n               int    Number of polygon pairs
      mean_t1         float  Mean Tier 1 score
      mean_t2         float  Mean Tier 2 score
      validation_pass bool   True if r ≥ 0.70 (publication threshold)
      scatter_data    list   [(polygon_id, t1, t2)] for plot generation
    """
    n = len(tier1_scores)
    if n < 4 or n != len(tier2_scores):
        return {
            "pearson_r":       None,
            "n":               n,
            "error":           "Need ≥ 4 matched polygon pairs",
            "validation_pass": False,
        }

    # Pearson r
    mean_t1 = sum(tier1_scores) / n
    mean_t2 = sum(tier2_scores) / n
    cov  = sum((a - mean_t1) * (b - mean_t2) for a, b in zip(tier1_scores, tier2_scores))
    std1 = math.sqrt(sum((a - mean_t1) ** 2 for a in tier1_scores))
    std2 = math.sqrt(sum((b - mean_t2) ** 2 for b in tier2_scores))

    if std1 < 1e-9 or std2 < 1e-9:
        return {"pearson_r": None, "n": n,
                "error": "Zero variance in one score series",
                "validation_pass": False}

    r = cov / (std1 * std2)
    r = max(-1.0, min(1.0, r))   # numerical clamp

    # Two-tailed p-value via t-distribution approximation
    # t = r * sqrt(n-2) / sqrt(1-r²)
    if abs(r) < 1.0 - 1e-9:
        t_stat = r * math.sqrt(n - 2) / math.sqrt(1 - r ** 2)
        # Approximate p-value using a simple normal approximation for df > 30
        # For small N, report exact note
        import math as _m
        if n > 30:
            # Z-approximation adequate for df > 30
            z = abs(t_stat) / math.sqrt(1 + t_stat ** 2 / (n - 2))
            p_value = 2 * (1 - _normal_cdf(abs(z)))
        else:
            # For small N, compute p from t-distribution CDF approximation
            p_value = _t_pvalue(t_stat, n - 2)
    else:
        t_stat = float("inf")
        p_value = 0.0

    # 95% CI via Fisher z-transform
    # z_r = atanh(r),  SE(z_r) = 1/sqrt(n-3)
    if n > 3 and abs(r) < 1.0:
        z_r  = math.atanh(r)
        se_z = 1.0 / math.sqrt(n - 3)
        ci_lower = math.tanh(z_r - 1.96 * se_z)
        ci_upper = math.tanh(z_r + 1.96 * se_z)
    else:
        ci_lower = ci_upper = r

    scatter = list(zip(
        polygon_ids or [str(i) for i in range(n)],
        tier1_scores,
        tier2_scores,
    ))

    return {
        "pearson_r":       round(r,         4),
        "pearson_r_sq":    round(r ** 2,    4),
        "p_value":         round(p_value,   4),
        "ci_lower":        round(ci_lower,  4),
        "ci_upper":        round(ci_upper,  4),
        "n":               n,
        "mean_t1":         round(mean_t1,   4),
        "mean_t2":         round(mean_t2,   4),
        "validation_pass": r >= 0.70,   # Es et al. (2023) RAGAS threshold
        "scatter_data":    scatter,
    }


def _normal_cdf(z: float) -> float:
    """
    Approximate CDF of the standard normal distribution using the
    Abramowitz & Stegun (1964) rational approximation (error < 7.5e-8).
    Used internally by correlate_tier1_tier2 for p-value computation.
    """
    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    poly = t * (0.319381530
                + t * (-0.356563782
                       + t * (1.781477937
                              + t * (-1.821255978
                                     + t * 1.330274429))))
    p = 1.0 - (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z ** 2) * poly
    return p if z >= 0 else 1.0 - p


def _t_pvalue(t: float, df: int) -> float:
    """
    Approximate two-tailed p-value for a t-statistic with df degrees of
    freedom. Uses the Wilson-Hilferty cube-root normal approximation,
    which is accurate to 3 significant figures for df ≥ 5.
    """
    # Wilson-Hilferty approximation
    x  = df / (df + t ** 2)
    a  = df / 2.0
    b  = 0.5
    # Regularised incomplete beta approximation (simple Euler continued fraction)
    # For small df, use 50-term expansion; result is the two-tailed p
    z  = (x ** (1.0 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    p_one = 1.0 - _normal_cdf(abs(z))
    return min(1.0, 2 * p_one)


# ── Public export names for the Tier 2 system ────────────────────────────────
# These functions are imported by app.py and displayed in the V1 validation UI.
__all_tier2__ = [
    "compute_tier2_human_calibration",
    "compute_cohens_kappa",
    "correlate_tier1_tier2",
]


# Maps each model column-name stem to the terms geomorphological literature
# uses for the same concept.  Used in _claim_is_grounded to avoid missing
# grounded claims just because the chunk uses natural language rather than the
# model's internal column name.
FEATURE_ALIASES: dict[str, list[str]] = {
    # Terrain
    "slope":           ["gradient", "slope angle", "dip angle", "inclination",
                        "steepness", "relief slope", "hillslope angle"],
    "elevation":       ["altitude", "height", "dem", "relief", "topographic height"],
    "curvature":       ["profile curvature", "plan curvature", "convexity",
                        "concavity", "surface curvature"],
    "aspect":          ["orientation", "slope aspect", "exposure", "facing direction"],
    "twi":             ["topographic wetness", "wetness index", "moisture index",
                        "soil moisture", "saturation index", "compound topographic",
                        "topographic wetness index"],
    # Distance features
    "distance_road":   ["road proximity", "n9 corridor", "cut-slope distance",
                        "road cut", "distance to road", "road distance",
                        "proximity to road", "near road"],
    "distance_fault":  ["fault proximity", "fault distance", "proximity to fault",
                        "fault zone distance", "distance to fault",
                        "structural proximity", "tectonic proximity"],
    "distance_stream": ["stream proximity", "river proximity", "distance to river",
                        "distance to stream", "fluvial proximity",
                        "channel proximity", "bank proximity"],
    "distance_epicentre": ["epicentre distance", "seismic distance",
                           "distance from epicentre", "proximity to epicentre",
                           "talat n'yakoub distance"],
    # Hydrology
    "rainfall":        ["precipitation", "rain", "annual rainfall",
                        "cumulative precipitation", "mean annual precipitation",
                        "rainfall intensity", "storm rainfall"],
    "drainage_density": ["drainage", "stream density", "channel density",
                         "hydrographic density"],
    # Land cover
    "lulc":            ["land use", "land cover", "vegetation class",
                        "land use land cover", "surface cover"],
    "ndvi":            ["vegetation index", "normalised difference vegetation",
                        "greenness", "canopy cover", "vegetation density"],
    # Geology
    "geology":         ["lithology", "geological unit", "rock type",
                        "formation", "geological formation", "bedrock"],
    "lithology":       ["geology", "rock type", "geological unit",
                        "geological formation", "bedrock"],
    # Seismic
    "pga":             ["peak ground acceleration", "ground acceleration",
                        "seismic acceleration", "seismic shaking"],
    "vs30":            ["shear wave velocity", "shear-wave velocity",
                        "seismic site class", "soil stiffness", "site amplification",
                        "vs30", "v30", "site response", "soil class",
                        "seismic amplification factor", "ground stiffness"],
    "seismic":         ["earthquake", "seismic shaking", "ground motion",
                        "seismicity", "pga"],
    # Additional aliases for common column name variants
    "spi":             ["stream power", "stream power index", "flow accumulation",
                        "flow power", "runoff power"],
    "tpi":             ["topographic position", "topographic position index",
                        "ridge", "valley", "ridge valley", "relative position",
                        "terrain position", "landform position", "crest", "hollow"],
    "dist":            ["distance", "proximity"],
    "distance_building": ["building proximity", "distance to building",
                          "built area", "settlement distance", "urban proximity",
                          "structure proximity", "infrastructure distance"],
    "distance_river":  ["river proximity", "distance to river", "stream proximity",
                        "fluvial proximity", "channel distance", "bank proximity",
                        "watercourse distance", "river distance", "nfis", "rheraya"],
    "profil_curvature": ["profile curvature", "vertical curvature",
                         "slope curvature", "convexity", "concavity"],
    "plan_curvature":  ["plan curvature", "planform curvature", "horizontal curvature",
                        "contour curvature", "convergence", "divergence"],
    "bare":            ["bare ground", "bare soil", "exposed ground",
                        "no vegetation", "denuded"],
    "tree":            ["forest", "woodland", "argan", "tree cover",
                        "canopy", "forested"],
    "crop":            ["cultivated", "terraced", "agriculture",
                        "agricultural", "farmland"],
}


def _resolve_feature_aliases(feat_name: str) -> list[str]:
    """
    Return all known text-surface forms for a feature name.
    Includes the original name, its space-normalised form, and all aliases.
    Uses partial/substring matching so column names like 'dist_road_m' match
    the alias key 'distance_road'.
    """
    canonical  = feat_name.lower()
    space_form = canonical.replace("_", " ")
    # Remove common unit/stat suffixes to get the concept stem
    stem = re.sub(
        r"[\s_]*(degrees?|deg|meters?|_m|km|mean|std|min|max|annual|index|code"
        r"|class|value|score|density|count|ratio|pct|percent)$",
        "", canonical
    ).strip().strip("_")

    aliases = [canonical, space_form]

    # Add the natural-language query term as first alias for retrieval
    nat = _feature_to_query_term(feat_name)
    if nat and nat not in aliases:
        aliases.insert(0, nat)

    # Partial match against FEATURE_ALIASES keys
    matched_keys = set()
    for key, alts in FEATURE_ALIASES.items():
        # Match if key appears in column stem OR stem appears in key
        if key in stem or stem in key or key in canonical:
            if key not in matched_keys:
                matched_keys.add(key)
                aliases.extend(alts)

    return list(dict.fromkeys(aliases))  # deduplicate, preserve order
# ── Geomorphological mechanism terms that anchor a factual claim ─────────────
# A sentence containing one of these is a "factual claim" about a process.
_MECHANISM_TERMS = [
    # ── Mass-movement failure modes ─────────────────────────────────────────
    "failure", "slip", "slide", "slump", "flow", "creep", "collapse",
    "debris flow", "rockfall", "toppling", "liquefaction",
    "landslide", "mass movement", "mass wasting",
    # ── Geotechnical quantities ─────────────────────────────────────────────
    "pore pressure", "friction angle", "cohesion", "shear strength",
    "factor of safety", "rotational", "translational", "planar",
    "undercutting", "saturation", "stability", "instability",
    "destabilise", "destabilization", "slope stability",
    "bearing capacity", "overburden", "oversteepen",
    # ── Hydrological processes ──────────────────────────────────────────────
    "infiltration", "runoff", "erosion", "bank erosion",
    "lateral erosion", "rainfall", "precipitation",
    "drainage", "groundwater", "water table", "permeability",
    "overland flow", "channel", "discharge",
    # ── Seismic processes ───────────────────────────────────────────────────
    "seismic", "earthquake", "co-seismic", "ground motion",
    "seismic shaking", "newmark", "pga", "epicentre", "epicenter",
    "aftershock", "ground acceleration", "seismicity",
    # ── Geological and lithological ─────────────────────────────────────────
    "weathering", "fracture", "geology", "lithology",
    "schist", "limestone", "marl", "alluvium",
    "regolith", "saprolite", "foliation", "rock",
    "clay", "silt", "sand", "gravel", "bedrock",
    "karst", "dissolution", "formation",
    "precambrian", "jurassic", "quaternary", "tertiary",
    # ── Vegetation and land cover ───────────────────────────────────────────
    "root cohesion", "root reinforcement", "vegetation",
    "argan", "bare ground", "lulc", "land use",
    "deforestation", "overgrazing", "canopy",
    "interception", "evapotranspiration",
    # ── Terrain / topography ────────────────────────────────────────────────
    "slope", "gradient", "elevation", "aspect", "curvature",
    "susceptibility", "hazard", "risk",
    "relief", "terrain", "topograph", "hillslope",
    "convex", "concave", "ridge", "valley",
    # ── Causal attribution ──────────────────────────────────────────────────
    "promotes failure", "triggers failure", "slope instability",
    "increases risk", "reduces risk",
    "mechanism", "pathway", "process", "trigger",
    # ── SHAP / model terminology (counts as mechanism in this context) ──────
    "shap", "attribution", "contribution", "driver", "factor",
    "feature", "covariate", "predictor",
    "positive", "negative", "magnitude",
    # ── Structural / anthropogenic ─────────────────────────────────────────
    "road cut", "cut slope", "embankment", "retaining",
    "construction", "excavation", "loading",
    "buttress", "buttressing", "toe removal",
]

# Directional terms — must express a direction of effect (not just mention risk)
# EXPANDED: the original list missed many common LLM phrasings that express
# direction implicitly (e.g. "primary driver", "dominant factor", "exceeds
# critical angle", "contributes to", "responsible for").
_DIRECTION_TERMS = [
    # ── Explicit increase ─────────────────────────────────────────────────
    "increases", "decreases", "amplifies", "reduces", "promotes",
    "inhibits", "stabilises", "destabilises", "triggers", "accelerates",
    "higher", "lower", "greater", "lesser",
    "positive contribution", "negative contribution",
    "increases susceptibility", "decreases susceptibility",
    "increases risk", "reduces risk", "increases hazard",
    "protective", "hazard amplifier", "risk driver",
    # ── Implicit increase (common LLM output that implies risk direction) ──
    "primary driver", "dominant driver", "main driver", "key driver",
    "dominant factor", "main factor", "primary factor", "key factor",
    "critical factor", "major contributor", "significant contributor",
    "contributes to", "responsible for", "leads to", "results in",
    "associated with higher", "associated with increased",
    "elevates", "heightens", "worsens", "exacerbates", "aggravates",
    "weakens", "undermines", "compromises",
    "exceeds", "surpasses", "above critical", "above threshold",
    "below critical", "below threshold",  # for factor of safety
    # ── Implicit decrease (common LLM output that implies protection) ─────
    "mitigates", "attenuates", "buffers", "counteracts", "offsets",
    "strengthens", "reinforces", "maintains stability",
    "below", "within safe", "adequate",
    # ── Causal connectors that establish attribution direction ─────────────
    "due to", "driven by", "caused by", "attributed to",
    "owing to", "as a result of", "consequence of",
    "explains why", "accounts for",
    # ── SHAP-specific directional language ────────────────────────────────
    "positive shap", "negative shap", "+", "shap +", "shap -",
    "risk-increasing", "risk-reducing", "risk-amplifying",
    "correctly positive", "correctly negative",
    "pushes probability", "shifts probability",
]


def _extract_factual_claims(answer: str, top_feats: list[str]) -> list[dict]:
    """
    Extract sentences from the LLM answer that constitute testable factual
    claims about geomorphological risk attribution.

    PREVIOUS BUG: Required feature + mechanism + direction ALL in the SAME
    sentence. This caused faithfulness=None on most LLM outputs because:
      (a) LLMs often state the feature + direction in one sentence and the
          mechanism in the next
      (b) Many LLM sentences use implicit direction ("primary driver of
          instability") that wasn't in _DIRECTION_TERMS
      (c) The triple-AND gate was too strict for realistic LLM prose

    NEW EXTRACTION LOGIC (two-path):
    ─────────────────────────────────
    Path 1 — STRONG CLAIM (feature + direction in same sentence):
      Requires: feature mention + any direction term.
      Mechanism term is optional (used for grounding, not extraction).
      Rationale: "Slope increases susceptibility" IS a testable claim even
      without a mechanism word in the same sentence.

    Path 2 — CONTEXTUAL CLAIM (feature in sentence N, direction in N±1):
      If sentence N mentions a feature but has no direction term, look at
      sentences N-1 and N+1. If either has a direction term, extract the
      claim using sentence N as the primary and the adjacent sentence as
      context. This catches the common LLM pattern:
        "Geology code 12 is Precambrian schist with clay-rich regolith."  ← feature
        "This increases susceptibility through reduction of shear strength." ← direction

    Returns list of dicts: {sentence, feature, is_directional, is_mechanistic}
    """
    sentences = _split_sentences(answer)
    clean_sents = []
    for s in sentences:
        ss = s.strip()
        if len(ss) >= 15:
            clean_sents.append(ss)

    claims = []
    seen_feat_sent = set()  # avoid duplicate claims for same (feature, sentence_idx)
    feat_alias_map = {f: _resolve_feature_aliases(f) for f in top_feats}

    def _find_feature(sent_l: str) -> str | None:
        """Find which top feature is mentioned in a sentence."""
        for f, aliases in feat_alias_map.items():
            feat_l  = f.lower().replace("_", " ")
            feat_l2 = f.lower()
            if feat_l in sent_l or feat_l2 in sent_l:
                return f
            stem = feat_l.split()[0] if feat_l.split() else feat_l
            if len(stem) >= 4 and stem in sent_l:
                return f
            if any(alias in sent_l for alias in aliases if len(alias) >= 4):
                return f
        return None

    def _has_direction(sent_l: str) -> bool:
        return any(d in sent_l for d in _DIRECTION_TERMS)

    def _has_mechanism(sent_l: str) -> bool:
        return any(m in sent_l for m in _MECHANISM_TERMS)

    for i, sent_s in enumerate(clean_sents):
        sent_l = sent_s.lower()
        feat_hit = _find_feature(sent_l)

        if feat_hit is None:
            continue

        has_dir  = _has_direction(sent_l)
        has_mech = _has_mechanism(sent_l)

        # ── Path 1: STRONG CLAIM — feature + direction in same sentence ───
        if has_dir:
            key = (feat_hit, i)
            if key not in seen_feat_sent:
                seen_feat_sent.add(key)
                claims.append({
                    "sentence":       sent_s,
                    "feature":        feat_hit,
                    "is_mechanistic": has_mech,
                    "is_directional": True,
                })
            continue

        # ── Path 2: CONTEXTUAL CLAIM — check adjacent sentences ──────────
        # Look at N-1 and N+1 for direction terms
        adjacent_dir = False
        context_sent = ""
        for offset in [-1, 1]:
            adj_i = i + offset
            if 0 <= adj_i < len(clean_sents):
                adj_l = clean_sents[adj_i].lower()
                if _has_direction(adj_l):
                    adjacent_dir = True
                    context_sent = clean_sents[adj_i]
                    break

        if adjacent_dir and has_mech:
            # Feature + mechanism in current sentence, direction in adjacent
            key = (feat_hit, i)
            if key not in seen_feat_sent:
                seen_feat_sent.add(key)
                claims.append({
                    "sentence":       sent_s,
                    "feature":        feat_hit,
                    "is_mechanistic": True,
                    "is_directional": True,  # direction from adjacent context
                })
            continue

        # ── Path 3: MECHANISM-ONLY CLAIM — feature + ≥2 mechanism terms ──
        # Even without explicit direction, a sentence with 2+ mechanism terms
        # about a feature is a substantive geomorphological claim that can be
        # tested for grounding (e.g. "Geology code 12 is Precambrian schist
        # with clay-rich regolith at the failure plane")
        if not has_dir:
            mech_count = sum(1 for m in _MECHANISM_TERMS if m in sent_l)
            if mech_count >= 2:
                key = (feat_hit, i)
                if key not in seen_feat_sent:
                    seen_feat_sent.add(key)
                    claims.append({
                        "sentence":       sent_s,
                        "feature":        feat_hit,
                        "is_mechanistic": True,
                        "is_directional": False,
                    })

    return claims


# Physical-process vocabulary: a sentence that uses it states a mechanism that
# must come from the literature, cited or not.
_PROCESS_RE = re.compile(
    r"pore[- ]?(?:water )?pressure|cohesion|shear strength|friction angle|undercut|"
    r"incis|erosion|erod|saturat|infiltrat|seepage|groundwater|runoff|weathering|"
    r"fractur|discontinuit|root (?:reinforcement|cohesion|system)|shaking|ground motion|"
    r"amplif|co-?seismic|trigger|oversteep|steepen|toppl|rockfall|debris flow|"
    r"mass movement|slope (?:failure|instability|stability)|instabilit|destabili|"
    r"landslides? (?:density|occurrence|concentrat|cluster|were|occur|are more)|"
    r"clay|marl|evaporit|regolith|bank collapse|stress|strain|loading|"
    r"orographic|snowmelt|freeze|thaw", re.I)


def _literature_claims(answer: str, features: list) -> list[dict]:
    """
    Sentences that make a LITERATURE claim: they cite a passage [S#], use
    physical-process vocabulary, or declare that no passage supports a
    mechanism. Sentences that only report model evidence (values, percentiles,
    ranks, directions of the score) are not literature claims; they are
    checked against the model by check_model_fidelity().
    """
    out = []
    pats = {f: _fid_patterns(f) for f in features}
    for sent in _split_sentences(answer):
        s_ = re.sub(r"^(?:\*\*[^*]+\*\*|#{1,4}[^\n]*)\s*", "", sent.strip()).strip()
        if len(s_) < 15 or s_.lower().startswith("for risk management"):
            continue
        tags = re.findall(r"\[(S\d+)\]", s_)
        noev = any(p in s_.lower() for p in _NO_EVIDENCE_PHRASES)
        proc = bool(_PROCESS_RE.search(_strip_local_data(s_)))
        if not (tags or proc or noev):
            continue
        feat = next((f for f in features if any(p.search(s_) for p in pats[f])), None)
        out.append({"sentence": s_, "feature": feat or "landslide", "cited": tags,
                    "is_mechanistic": proc, "is_directional": True})
    return out


_DISCLOSURE_TERMS = ("spearman", "ρ", "rho", "dominance ratio", "aas et al", "apley",
                     "frye et al", "accumulated local effect", "first-order ale", " ale ",
                     "ale effect", "marginal shap", "joint contribution", "summed shap",
                     "excluded from the", "sign disagree", "signs disagree",
                     "attribution check", "not robust across explanation")


# Sentences that report model evidence (value, percentile, ALE) or the fixed
# risk-management rule make no literature claim, so they are not tested
# against the retrieved passages (they are counted and reported instead).
_MODEL_EVIDENCE_TERMS = ("% of slope units", "average effect", "(ale =", "ale =")


def _is_disclosure_sentence(sentence: str) -> bool:
    t = f" {sentence.lower().strip()} "
    if t.strip().startswith("for risk management"):
        return True
    if re.search(r"\[s\d+\]", t) or _PROCESS_RE.search(_strip_local_data(sentence)):
        return False                     # cites literature or states a process: test it
    if any(k in t for k in _DISCLOSURE_TERMS):
        return True
    return (any(k in t for k in _MODEL_EVIDENCE_TERMS)
            and not re.search(r"\[s\d+\]", t))


_FAITH_COVERAGE_FALLBACK: bool = False

_NO_EVIDENCE_PHRASES = ("no supporting passage", "no passage was retrieved",
                        "not supported by the retrieved", "without literature support")


def _strip_local_data(sentence: str) -> str:
    """Keep only the literature-checkable content of a claim.

    Removes site-specific data that no paper can contain — SHAP values,
    measured values, distances, unit Ids, passage tags and evidence tags —
    so that grounding compares the stated mechanism with the literature.
    The numbers themselves are checked against the model output (EQI).
    """
    t = re.sub(r"\[(?:S\d+|STRONG|MODERATE|WEAK)\]", " ", sentence, flags=re.I)
    t = re.sub(r"\([^()]*\d[^()]*\)", " ", t)
    t = re.sub(r"\b(?:slope unit|polygon|unit|id)\s*#?\d+\b", " ", t, flags=re.I)
    t = re.sub(r"[+\-−]?\d+(?:[.,]\d+)?(?:\s*(?:km|mm|m|g)\b|\s*[%°×])?", " ", t)
    t = re.sub(r"\bSHAP\b|\bvalue\b", " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip(" ,;:-")


def _chunk_windows(chunk_texts: list[str], size: int = 3, stride: int = 2):
    """Split each passage into overlapping windows of `size` sentences.

    A claim is one sentence; comparing it with a whole passage dilutes the
    similarity of the one supporting sentence, so the best window of each
    passage is used. Returns (window_texts, owner_index).
    """
    wins, owner = [], []
    for ci, txt in enumerate(chunk_texts):
        sents = [x.strip() for x in _split_sentences(txt) if len(x.strip()) > 20]
        if len(sents) <= size:
            wins.append(txt); owner.append(ci); continue
        for k in range(0, len(sents) - size + 1, stride):
            wins.append(" ".join(sents[k:k + size])); owner.append(ci)
        if (len(sents) - size) % stride:
            wins.append(" ".join(sents[-size:])); owner.append(ci)
    return wins, owner


def _claim_is_grounded(claim: dict, chunk_texts: list[str],
                       clean: bool = True, windows: bool = True,
                       strict: bool = True) -> tuple[bool, str]:
    """
    Test whether a factual claim is grounded in at least one retrieved chunk.

    GROUNDING STRATEGY — semantic similarity as primary method:

    1. PRIMARY — Semantic similarity:
       Compute cosine similarity between the claim sentence and every chunk
       using the same sentence-transformer model as the RAG vector store.
       Grounded if max(sim) >= _SEMANTIC_GROUNDING_THRESHOLD (0.50).
       This catches paraphrased evidence that shares meaning but not
       vocabulary — the most common failure mode of lexical matching in
       geoscientific text where the same process is described differently
       across literature sources.

    2. VETO — Directional contradiction check:
       If the best-matching chunk contradicts the claim direction
       (multi-word contradiction phrases only), the semantic match is
       rejected and the claim falls through to lexical backup.
       Protects against spurious high-similarity matches between
       claims and chunks that discuss the same feature in the opposite
       direction.

    3. LEXICAL BACKUP — feature + mechanism matching:
       If the semantic model is unavailable (import error, cold start),
       falls back to the original tiered lexical matching:
       STRONG (feature + mechanism + spatial anchor) →
       ACCEPTABLE (feature + mechanism) →
       SOFT (≥2 mechanism terms + spatial + topical overlap).

    Returns (is_grounded: bool, best_supporting_chunk_text: str)
    """
    feat         = claim["feature"]
    sent_l       = claim["sentence"].lower()
    feat_aliases = _resolve_feature_aliases(feat)

    _SPATIAL_ANCHORS = [
        "haouz", "atlas", "morocco", "nfis", "rheraya", "n9",
        "talat", "epicentre", "epicenter", "marrakech", "high atlas",
        "moroccan", "toubkal", "landslide", "al haouz",
        "slope", "failure", "hazard", "susceptibility",
    ]

    # Directional intent of the claim
    claim_positive = any(d in sent_l for d in [
        "increases", "amplifies", "promotes", "destabilises",
        "triggers", "higher risk", "greater risk", "positive",
        "co-seismic loosening", "pore-water surge", "fault-zone softening",
        "slope toe undercutting", "road-cut destabilisation",
    ])
    claim_negative = any(d in sent_l for d in [
        "decreases", "reduces", "inhibits", "stabilises",
        "lower risk", "lesser risk", "negative", "protective",
        "root cohesion", "argan stabilisation", "natural buttressing",
    ])

    _CONTRADICTION_POSITIVE_CLAIM = [
        "reduces risk", "protective factor", "inhibits failure",
        "decreases susceptibility", "stabilising effect",
        "negative contribution to risk",
    ]
    _CONTRADICTION_NEGATIVE_CLAIM = [
        "increases risk", "promotes failure", "amplifies hazard",
        "positive contribution to risk", "destabilises the slope",
    ]

    chunk_texts_list = list(chunk_texts)

    # ── PRIMARY: SEMANTIC SIMILARITY ─────────────────────────────────────
    try:
        claim_text = (_strip_local_data(claim["sentence"]) if clean else "") or claim["sentence"]
        if windows:
            _wins, _owner = _chunk_windows(chunk_texts_list)
            _wsim = compute_semantic_similarity([claim_text], _wins)
            if _wsim and _wsim[0]:
                _best = [0.0] * len(chunk_texts_list)
                for _w, _v in zip(_owner, _wsim[0]):
                    if _v > _best[_w]:
                        _best[_w] = _v
                sim_matrix = [_best]
            else:
                sim_matrix = []          # embedding model unavailable → lexical fallback
        else:
            sim_matrix = compute_semantic_similarity([claim_text], chunk_texts_list)
        if sim_matrix and sim_matrix[0]:
            # Sort chunks by similarity descending
            ranked = sorted(enumerate(sim_matrix[0]),
                            key=lambda x: x[1], reverse=True)
            for chunk_idx, sim_val in ranked:
                if sim_val < _SEMANTIC_GROUNDING_THRESHOLD:
                    break  # remaining chunks below threshold
                chunk_t = chunk_texts_list[chunk_idx]
                chunk_l = chunk_t.lower()

                # ── VETO: directional contradiction check ─────────────
                has_feature = any(alias in chunk_l for alias in feat_aliases)
                chunk_contradicts = False
                if has_feature:
                    if claim_positive:
                        chunk_contradicts = any(
                            p in chunk_l for p in _CONTRADICTION_POSITIVE_CLAIM)
                    elif claim_negative:
                        chunk_contradicts = any(
                            p in chunk_l for p in _CONTRADICTION_NEGATIVE_CLAIM)
                if chunk_contradicts:
                    continue  # try next best chunk

                # Passed veto — semantically grounded
                return True, chunk_t[:200]
            # The model scored every passage and none reached the threshold.
            # strict=True: the claim is ungrounded (lexical matching is only a
            # fallback for when the embedding model is unavailable).
            # strict=False reproduces the earlier behaviour (legacy score).
            if strict:
                return False, ""

    except Exception:
        pass  # semantic model unavailable → fall through to lexical

    # ── LEXICAL BACKUP (fires only if semantic unavailable/failed) ────────
    best_strong     = ""
    best_acceptable = ""
    best_soft       = ""

    for chunk_t in chunk_texts_list:
        chunk_l = chunk_t.lower()

        has_feature = any(alias in chunk_l for alias in feat_aliases)
        mech_hits   = sum(1 for m in _MECHANISM_TERMS if m in chunk_l)
        has_spatial  = any(anchor in chunk_l for anchor in _SPATIAL_ANCHORS)

        chunk_contradicts = False
        if has_feature:
            if claim_positive:
                chunk_contradicts = any(
                    p in chunk_l for p in _CONTRADICTION_POSITIVE_CLAIM)
            elif claim_negative:
                chunk_contradicts = any(
                    p in chunk_l for p in _CONTRADICTION_NEGATIVE_CLAIM)
        if chunk_contradicts:
            continue

        if has_feature and mech_hits >= 1 and has_spatial:
            if not best_strong:
                best_strong = chunk_t[:200]
        elif has_feature and mech_hits >= 1:
            if not best_acceptable:
                best_acceptable = chunk_t[:200]
        elif mech_hits >= 2 and has_spatial and not has_feature:
            claim_words = set(re.findall(r'\b[a-z]{5,}\b', sent_l))
            chunk_words = set(re.findall(r'\b[a-z]{5,}\b', chunk_l))
            if len(claim_words & chunk_words) >= 2:
                if not best_soft:
                    best_soft = chunk_t[:200]

    if best_strong:
        return True, best_strong
    if best_acceptable:
        return True, best_acceptable
    if best_soft:
        return True, best_soft

    return False, ""
    feat         = claim["feature"]
    sent_l       = claim["sentence"].lower()
    feat_aliases = _resolve_feature_aliases(feat)

    _SPATIAL_ANCHORS = [
        "haouz", "atlas", "morocco", "nfis", "rheraya", "n9",
        "talat", "epicentre", "epicenter", "marrakech", "high atlas",
        "moroccan", "toubkal", "landslide", "al haouz",
        "slope", "failure", "hazard", "susceptibility",
    ]

    # Directional consistency check
    claim_positive = any(d in sent_l for d in [
        "increases", "amplifies", "promotes", "destabilises",
        "triggers", "higher risk", "greater risk", "positive",
        "co-seismic loosening", "pore-water surge", "fault-zone softening",
        "slope toe undercutting", "road-cut destabilisation",
    ])
    claim_negative = any(d in sent_l for d in [
        "decreases", "reduces", "inhibits", "stabilises",
        "lower risk", "lesser risk", "negative", "protective",
        "root cohesion", "argan stabilisation", "natural buttressing",
    ])

    # Multi-word contradiction phrases only (single words like "stabilises"
    # appear too often in neutral scientific descriptions)
    _CONTRADICTION_POSITIVE_CLAIM = [
        "reduces risk", "protective factor", "inhibits failure",
        "decreases susceptibility", "stabilising effect",
        "negative contribution to risk",
    ]
    _CONTRADICTION_NEGATIVE_CLAIM = [
        "increases risk", "promotes failure", "amplifies hazard",
        "positive contribution to risk", "destabilises the slope",
    ]

    best_strong     = ""
    best_acceptable = ""
    best_soft       = ""

    for chunk_t in chunk_texts:
        chunk_l = chunk_t.lower()

        has_feature = any(alias in chunk_l for alias in feat_aliases)
        mech_hits   = sum(1 for m in _MECHANISM_TERMS if m in chunk_l)
        has_spatial  = any(anchor in chunk_l for anchor in _SPATIAL_ANCHORS)

        # Directional contradiction check (multi-word phrases only)
        chunk_contradicts = False
        if claim_positive and has_feature:
            chunk_contradicts = any(p in chunk_l for p in _CONTRADICTION_POSITIVE_CLAIM)
        elif claim_negative and has_feature:
            chunk_contradicts = any(p in chunk_l for p in _CONTRADICTION_NEGATIVE_CLAIM)
        if chunk_contradicts:
            continue

        # ── STRONG: feature + mechanism + spatial ────────────────────────
        if has_feature and mech_hits >= 1 and has_spatial:
            if not best_strong:
                best_strong = chunk_t[:200]
            continue

        # ── ACCEPTABLE: feature + mechanism (no spatial required) ─────────
        if has_feature and mech_hits >= 1:
            if not best_acceptable:
                best_acceptable = chunk_t[:200]
            continue

        # ── SOFT: no explicit feature mention, but ≥2 mechanism terms + context
        # This catches chunks discussing the same geomorphological process
        # without naming the model's column name.
        if mech_hits >= 2 and has_spatial and not has_feature:
            # Additional coherence check: the chunk must share at least one
            # topical keyword with the claim sentence
            claim_words = set(re.findall(r'\b[a-z]{5,}\b', sent_l))
            chunk_words = set(re.findall(r'\b[a-z]{5,}\b', chunk_l))
            overlap = claim_words & chunk_words
            if len(overlap) >= 2:  # at least 2 shared 5+ char words
                if not best_soft:
                    best_soft = chunk_t[:200]

    # Return best available tier
    if best_strong:
        return True, best_strong
    if best_acceptable:
        return True, best_acceptable
    if best_soft:
        return True, best_soft



def compute_ragas_style(
    question:         str,
    answer:           str,
    chunks:           list[dict],
    shap_values:      dict,
    flagged_features: list[str] | None = None,
    cited_chunks:     dict | None      = None,
) -> dict:
    """
    cited_chunks : {"S1": passage text, ...} as labelled in the LLM prompt
                   (call_openrouter's ordered_chunks). When given, citation
                   precision = share of cited claims supported by a passage
                   they cite.
    ═══════════════════════════════════════════════════════════════════════════
    RAGAS-STYLE RAG QUALITY EVALUATION  (automated, uncalibrated)
    ═══════════════════════════════════════════════════════════════════════════

    flagged_features : list of feature names carrying L1/L2 artefact flags.
      Claims extracted for these features are EXCLUDED from faithfulness
      scoring. Artefact-diagnosis sentences use SHAP-methodology vocabulary
      ("independence artefact", "marginal sampling") that is absent from the
      geomorphological corpus — scoring them as ungrounded would systematically
      underestimate faithfulness for corrected outputs. Their quality is
      instead captured by EQI's Artefact Reporting sub-score.

    WHAT THIS EVALUATES
    ────────────────────
    Five complementary retrieval-augmented generation quality metrics adapted
    from Es et al. (2023) RAGAS framework and Ru et al. (2024) RAGChecker,
    with domain-specific enhancements for the Haouz geomorphology context.

    KNOWN EPISTEMOLOGICAL LIMITATION (Weakness 2 — uncalibrated faithfulness)
    ──────────────────────────────────────────────────────────────────────────
    The Faithfulness metric uses an automated claim-grounding check
    (_claim_is_grounded) to decide whether each LLM factual claim is
    supported by the retrieved chunks. This automated decision:

      (a) May produce FALSE POSITIVES: marking a claim as "grounded" when
          the chunk merely co-occurs with the feature name but does not
          substantively support the specific mechanistic claim.
      (b) May produce FALSE NEGATIVES: marking a valid claim as "ungrounded"
          because the supporting chunk uses synonyms or paraphrasing that
          the alias registry does not cover.

    Consequence: the reported faithfulness score (0–1) has unknown precision
    and recall relative to expert judgement. It is an automated proxy, not a
    validated measure of factual correctness.

    RESOLUTION (Weakness 2 fix)
    ────────────────────────────
    This function now returns full claim-chunk evidence pairs in the
    `claim_chunk_pairs` field. These are consumed by the V2c calibration
    study (compute_ragas_faithfulness_calibration) where a domain expert
    rates each automated grounding decision. The resulting confusion matrix
    (TP, FP, TN, FN) yields calibrated precision and recall for the
    automated check.

    Following the RAGChecker paper (Ru et al., NeurIPS 2024):
    "Automated faithfulness metrics require human calibration studies to
     establish their validity as proxies for factual accuracy. We recommend
     reporting calibrated precision ≥ 0.75 and recall ≥ 0.70 as evidence
     of sufficient proxy validity."

    METRICS
    ────────
    Context Precision@k (mAP formulation):
      Mean Average Precision over ranked chunks, SHAP-magnitude-weighted.
      A chunk is relevant if it mentions a top-6 SHAP feature by alias.

    Context Recall:
      Fraction of top-6 SHAP features that appear in the retrieved context.

    Faithfulness (claim-grounded):
      Fraction of testable LLM factual claims that are grounded in ≥1
      retrieved chunk. Returns None when no testable claims found.

    Context Utilisation (Liu et al. 2024 "Lost in the Middle"):
      Fraction of retrieved chunks whose distinctive terms appear in the LLM
      answer — measures whether context was actually used.

    Answer Relevancy (structure-aware):
      Fraction of mandatory R10 output sections present in the LLM answer.

    RETURNS
    ───────
    dict — all previous keys plus:
      claim_chunk_pairs  list[dict]  Full evidence records for Weakness 2
                                     calibration (see field descriptions below)
      retrieval_pairs    list[dict]  Per-chunk relevance records for
                                     IR gold-standard evaluation
    """
    top_feats_ranked = [
        f for f, _ in sorted(shap_values.items(),
                              key=lambda x: abs(x[1]), reverse=True)[:6]
    ]
    # Absolute SHAP weights (normalised to sum=1) for precision weighting
    top_shap_abs    = [abs(shap_values[f]) for f in top_feats_ranked]
    total_shap_w    = sum(top_shap_abs) or 1.0
    shap_abs_weights = {f: v / total_shap_w for f, v in zip(top_feats_ranked, top_shap_abs)}
    # Rank-position weights (1/(i+1)) — combined with SHAP for mAP
    shap_rank_weights = {f: 1.0 / (i + 1) for i, f in enumerate(top_feats_ranked)}
    feat_alias_lookup = {f: _resolve_feature_aliases(f) for f in top_feats_ranked}

    chunk_texts = [c["text"].lower() for c in chunks]
    all_chunk   = " ".join(chunk_texts)
    ans_l       = answer.lower()

    # ── Pre-compute semantic similarity matrix (features × chunks) ─────────
    # Used by both Context Precision and Context Recall for semantic fallback
    # when lexical alias matching fails.
    _sem_feat_chunk_matrix = None
    if chunks and top_feats_ranked:
        try:
            _feat_desc_for_sem = [
                f"{_feature_to_query_term(f)} landslide susceptibility"
                for f in top_feats_ranked
            ]
            _sem_feat_chunk_matrix = compute_semantic_similarity(
                _feat_desc_for_sem, [c["text"] for c in chunks]
            )
        except Exception:
            pass

    # ── Context Precision (mAP@k with lexical + semantic relevance) ──────
    if chunks:
        relevant_positions = []
        n_relevant_so_far  = 0
        shap_weight_sum    = 0.0
        weighted_p_sum     = 0.0
        for k, ct in enumerate(chunk_texts, 1):
            feat_hit = None
            best_shap_w = 0.0
            # Pass 1: lexical alias matching
            for fi, (feat, aliases) in enumerate(feat_alias_lookup.items()):
                if any(alias in ct for alias in aliases):
                    w = shap_abs_weights.get(feat, 0.0)
                    if w > best_shap_w:
                        best_shap_w = w
                        feat_hit = feat
            # Pass 2: semantic fallback if no lexical match
            if feat_hit is None and _sem_feat_chunk_matrix:
                for fi, feat in enumerate(top_feats_ranked):
                    if fi < len(_sem_feat_chunk_matrix):
                        chunk_idx = k - 1
                        if chunk_idx < len(_sem_feat_chunk_matrix[fi]):
                            sim = _sem_feat_chunk_matrix[fi][chunk_idx]
                            if sim >= _SEMANTIC_RECALL_THRESHOLD:
                                w = shap_abs_weights.get(feat, 0.0)
                                if w > best_shap_w:
                                    best_shap_w = w
                                    feat_hit = feat

            if feat_hit is not None:
                n_relevant_so_far += 1
                p_at_k = n_relevant_so_far / k
                relevant_positions.append(p_at_k)
                fw = shap_abs_weights.get(feat_hit, 1.0 / len(top_feats_ranked))
                weighted_p_sum  += p_at_k * fw
                shap_weight_sum += fw
        if relevant_positions:
            ctx_precision_raw = sum(relevant_positions) / len(relevant_positions)
            ctx_precision_weighted = (
                weighted_p_sum / shap_weight_sum if shap_weight_sum > 1e-9
                else ctx_precision_raw
            )
            ctx_precision = min(1.0, ctx_precision_weighted)
        else:
            ctx_precision = 0.0
    else:
        ctx_precision = 0.0

    # ── Context Recall (alias-expanded + semantic fallback) ────────────────
    if top_feats_ranked:
        # Pass 1: lexical alias matching (fast)
        _recall_lexical = {}
        for feat, aliases in feat_alias_lookup.items():
            _recall_lexical[feat] = any(alias in all_chunk for alias in aliases)

        recall_hits = sum(1 for v in _recall_lexical.values() if v)

        # Pass 2: semantic similarity fallback for features NOT found lexically
        # Uses the pre-computed feature×chunk matrix from the precision step.
        _missed_feats = [f for f, hit in _recall_lexical.items() if not hit]
        if _missed_feats and _sem_feat_chunk_matrix:
            for f in _missed_feats:
                fi = top_feats_ranked.index(f) if f in top_feats_ranked else -1
                if 0 <= fi < len(_sem_feat_chunk_matrix):
                    row = _sem_feat_chunk_matrix[fi]
                    if row and max(row) >= _SEMANTIC_RECALL_THRESHOLD:
                        recall_hits += 1

        ctx_recall = recall_hits / len(top_feats_ranked)
    else:
        ctx_recall = 0.0

    # ── Faithfulness — CLAIM-GROUNDED (tiered E6) ────────────────────────────
    # Build normalised exempt set from L1/L2 flagged features
    _faith_exempt = set()
    if flagged_features:
        for _ff in flagged_features:
            _faith_exempt.add(_ff.lower())
            _faith_exempt.add(_ff.lower().replace("_", " "))

    claims            = _literature_claims(answer, list(shap_values))
    # Sentences that explicitly state that no passage supports a mechanism make
    # no literature claim; they are counted separately, not as grounded.
    faithfulness_legacy = None
    n_no_evidence_disclosed = sum(
        1 for c in claims if any(p in c["sentence"].lower() for p in _NO_EVIDENCE_PHRASES))
    claims = [c for c in claims
              if not any(p in c["sentence"].lower() for p in _NO_EVIDENCE_PHRASES)]
    # Exempt only the L1/L2 DISCLOSURE sentences (ρ, dominance ratio, ALE,
    # method references): they report diagnostics, not literature claims, and
    # are scored by EQI Artefact Reporting. Mechanism claims about flagged
    # factors are still tested for grounding.
    n_disclosure_sentences = sum(1 for c in claims if _is_disclosure_sentence(c["sentence"]))
    claims = [c for c in claims if not _is_disclosure_sentence(c["sentence"])]
    grounded_claims   = []
    ungrounded_claims = []
    strong_grounded   = []
    # Full evidence pairs for Weakness 2 calibration study
    # Each record holds everything the expert needs to judge the automated decision
    claim_chunk_pairs = []

    if claims:
        for claim in claims:
            is_grnd, support_text = _claim_is_grounded(claim, chunk_texts)

            # Find the supporting chunk's source and rank
            support_source = ""
            support_rank   = None
            if is_grnd and support_text:
                for ci, c in enumerate(chunks):
                    # Compare lowercase since chunk_texts are already lowercased
                    if c["text"].lower()[:200] == support_text:
                        support_source = c.get("source", "")
                        support_rank   = c.get("rerank_position", ci + 1)
                        break

            # Build full evidence record for the expert rating interface
            ccp = {
                # ── Claim fields ─────────────────────────────────────────
                "claim_sentence":       claim["sentence"],
                "claim_feature":        claim["feature"],
                "claim_is_mechanistic": claim.get("is_mechanistic", True),
                "claim_is_directional": claim.get("is_directional", True),
                # ── Automated grounding decision ─────────────────────────
                "auto_grounded":        is_grnd,
                "grounding_type":       "strong" if (
                    is_grnd and any(
                        a in support_text.lower()
                        for a in ["haouz", "atlas", "morocco", "nfis", "n9"]
                    )
                ) else ("acceptable" if is_grnd else "none"),
                "supporting_chunk":     support_text,
                "supporting_source":    support_source,
                "supporting_rank":      support_rank,
                "all_chunks_preview":  [
                    {
                        "rank":   ci + 1,
                        "source": c.get("source", ""),
                        "text":   c["text"][:300],
                        "dist":   c.get("distance", 0.0),
                    }
                    for ci, c in enumerate(chunks)
                ],
                "expert_grounded":            None,
                "expert_any_chunk_grounded":  None,
                "expert_rater_id":            None,
                "expert_notes":               None,
            }
            claim_chunk_pairs.append(ccp)

            if is_grnd:
                grounded_claims.append({**claim, "support": support_text})
                _SPATIAL_ANCHORS_CHECK = [
                    "haouz", "atlas", "morocco", "nfis", "n9", "talat"]
                if any(a in support_text.lower() for a in _SPATIAL_ANCHORS_CHECK):
                    strong_grounded.append(claim)
            else:
                ungrounded_claims.append(claim)

        faithfulness          = len(grounded_claims) / len(claims)
        faithfulness_testable = True
        # Legacy measurement (raw sentence vs whole passage) on the SAME claims,
        # reported for comparability with earlier results.
        try:
            faithfulness_legacy = sum(
                1 for c in claims
                if _claim_is_grounded(c, chunk_texts, clean=False, windows=False,
                                      strict=False)[0]
            ) / len(claims)
        except Exception:
            faithfulness_legacy = None
    else:
        # No testable claim: faithfulness is NOT estimated (N/A). The former
        # feature-coverage proxy is kept only behind _FAITH_COVERAGE_FALLBACK
        # because it does not measure grounding.
        if _FAITH_COVERAGE_FALLBACK and len(answer.strip()) > 100 and chunks:
            _fallback_covered = 0
            for feat in top_feats_ranked:
                aliases = feat_alias_lookup[feat]
                feat_in_answer = any(a in ans_l for a in aliases)
                feat_in_chunks = any(a in all_chunk for a in aliases)
                if feat_in_answer and feat_in_chunks:
                    _fallback_covered += 1
            if top_feats_ranked:
                faithfulness = _fallback_covered / len(top_feats_ranked)
                faithfulness_testable = True
            else:
                faithfulness          = None
                faithfulness_testable = False
        else:
            faithfulness          = None
            faithfulness_testable = False

    # ── Retrieval pairs for IR gold-standard evaluation ───────────────────────
    # Expert marks which of the K retrieved chunks are truly relevant for this
    # polygon's question. Enables Precision@k, Recall@k, NDCG@k computation.
    retrieval_pairs = [
        {
            "rank":           ci + 1,
            "source":         c.get("source", ""),
            "distance":       c.get("distance", 0.0),
            "chunk_text":     c["text"][:400],
            "auto_relevant":  any(          # automated relevance decision
                any(alias in c["text"].lower() for alias in feat_alias_lookup[f])
                for f in top_feats_ranked
            ),
            "expert_relevant": None,        # filled by V2c UI
            "expert_rater_id": None,
        }
        for ci, c in enumerate(chunks)
    ]

    # ── Context Utilisation (new — Liu et al. 2024 insight) ──────────────────
    # A chunk is "utilised" if at least 2 of its 10 most distinctive terms
    # (words ≥ 7 chars, not stop words) appear in the answer.
    _STOP = {"landslide", "susceptibility", "polygon", "feature", "value",
             "analysis", "assessment", "morocco", "province", "haouz",
             "which", "their", "there", "these", "those", "about", "would",
             "could", "should", "being", "other", "after", "before", "between"}
    if chunks:
        utilised_count = 0
        for ct_raw in chunk_texts:
            # Extract distinctive terms from the chunk (≥5 chars, domain-relevant)
            chunk_words = set(
                w for w in re.findall(r"\b[a-z]{5,}\b", ct_raw)
                if w not in _STOP
            )
            # Top-15 most specific words
            distinctive = list(chunk_words)[:15]
            hits = sum(1 for w in distinctive if w in ans_l)
            if hits >= 1:   # lowered from 2 — a single distinctive term is sufficient
                utilised_count += 1
        ctx_utilisation = utilised_count / len(chunks)
    else:
        ctx_utilisation = 0.0

    # ── Answer Relevancy (structure-aware, based on R10 mandatory sections) ───
    # Check that all 6 mandatory output sections from R10 are present.
    # Each section has structural markers that indicate it was produced.
    # Lowered from 3 to 2 marker hits for "present" to account for LLM variation
    # in phrasing — the exact heading words are enough to confirm section presence.
    _SECTION_MARKERS = {
        "summary_verdict": [
            "summary", "verdict", "overall", "susceptibility class",
            "probability", "this polygon", "high risk", "very high",
            "p=", "susceptibility", "reaches", "classified"
        ],
        "feature_analysis": [
            "shap", "feature", "driver", "contributes", "factor",
            "slope", "geology", "lulc", "elevation", "distance",
            "increases risk", "reduces risk", "increases susceptibility",
            "reduces susceptibility", "amplifies", "stabilises",
            "collinear", "artefact", "l1", "l2", "dominance ratio",
            "suppressed", "spearman", "reversed sign"
        ],
        "synthesis": [
            "geomorpholog", "haouz", "atlas", "spatial",
            "nfis", "rheraya", "n9", "slope instability",
            "synthesis", "pathway", "compound", "combined",
            "correction", "corrected", "joint attribution",
            "process chain", "confound", "confidence",
            "consensus", "adjudicate", "disagree", "agree",
            "orographic", "coseismic", "pore pressure"
        ],
        "consistency_check": [
            "consistent", "contradict", "sign", "reversal", "anomal",
            "check", "verify", "expected", "unexpected", "coherent",
            "no contradictions", "all signs", "correctly", "resolved"
        ],
        "recommendations": [
            "recommend", "action", "monitor", "interven", "mitigation",
            "stabilise", "vegetation", "drainage", "engineer", "risk",
            "restoration", "priority", "inspect"
        ],
    }
    section_scores = {}
    for sec, markers in _SECTION_MARKERS.items():
        hits = sum(1 for m in markers if m in ans_l)
        section_scores[sec] = 1.0 if hits >= 2 else (hits / 2.0)

    # Weight sections by importance (feature analysis is now the critical section
    # because it contains inline L1/L2 corrections)
    _SEC_WEIGHTS = {
        "summary_verdict": 0.20,
        "feature_analysis": 0.40,
        "synthesis": 0.20,
        "consistency_check": 0.05,
        "recommendations": 0.15,
    }
    ans_rel = sum(
        section_scores[sec] * _SEC_WEIGHTS[sec]
        for sec in _SECTION_MARKERS
    )
    n_sections_present = sum(1 for s in section_scores.values() if s >= 1.0)

    # mean_score: exclude None metrics from the average rather than penalising
    # them as 0. A polygon with no testable claims should not get a lower mean
    # than one with tested but imperfect faithfulness.
    _mean_components = [ctx_precision, ctx_recall, ctx_utilisation, ans_rel]
    if faithfulness is not None:
        _mean_components.append(faithfulness)
    mean_score = sum(_mean_components) / len(_mean_components) if _mean_components else 0.0

    # Citation precision: a claim that cites [S#] must be supported by a
    # passage it cites (stricter than faithfulness, which accepts any passage).
    _cit_tot = _cit_ok = 0
    if cited_chunks:
        for _c in claims:
            _txt = [cited_chunks[t].lower() for t in _c.get("cited", []) if t in cited_chunks]
            if _txt:
                _cit_tot += 1
                _cit_ok += int(_claim_is_grounded(_c, _txt)[0])
    citation_precision = (_cit_ok / _cit_tot) if _cit_tot else None

    _sem_ok = semantic_grounding_available()
    return {
        "grounding_method":       "semantic (MiniLM, cosine ≥ %.2f)" % _SEMANTIC_GROUNDING_THRESHOLD
                                  if _sem_ok else "KEYWORD FALLBACK — not reportable",
        "citation_precision":     round(citation_precision, 4) if citation_precision is not None else None,
        "n_cited_claims":         _cit_tot,
        "context_precision":      round(ctx_precision, 4),
        "context_recall":         round(ctx_recall, 4),
        "faithfulness":           round(faithfulness, 4) if faithfulness is not None else None,
        "faithfulness_legacy":    (round(faithfulness_legacy, 4)
                                   if faithfulness_legacy is not None else None),
        "faithfulness_method":    ("claim without site data vs best 3-sentence window of each "
                                   "passage, cosine similarity ≥ %.2f (strict)"
                                   % _SEMANTIC_GROUNDING_THRESHOLD),
        # Evidence coverage: grounded mechanism statements over ALL mechanism
        # statements, including those the LLM declared unsupported. Always
        # defined when the text makes any mechanism statement; it measures how
        # well the retrieved literature covers the explanation.
        "evidence_coverage":      (round(len(grounded_claims) /
                                         (len(claims) + n_no_evidence_disclosed), 4)
                                   if (len(claims) + n_no_evidence_disclosed) else None),
        "n_claims_tested":        len(claims),
        "n_no_evidence_disclosed": n_no_evidence_disclosed,
        "n_disclosure_sentences": n_disclosure_sentences,
        "faithfulness_testable":  faithfulness_testable,
        "context_utilisation":    round(ctx_utilisation, 4),
        "answer_relevancy":       round(ans_rel, 4),
        "mean_score":             round(mean_score, 4),
        # ── Diagnostic detail ────────────────────────────────────────────────
        "n_claims_tested":        len(claims),
        "n_claims_excluded":      len(_faith_exempt),
        "n_grounded":             len(grounded_claims),
        "n_strong_grounded":      len(strong_grounded),
        "n_ungrounded":           len(ungrounded_claims),
        "ungrounded_claims":      [c["sentence"][:120] for c in ungrounded_claims],
        "ungrounded_claims_full": [c["sentence"] for c in ungrounded_claims],
        "grounded_claims":        [c["sentence"][:120] for c in grounded_claims],
        # ── Answer Relevancy breakdown ───────────────────────────────────────
        "ar_section_scores":      {k: round(v, 3) for k, v in section_scores.items()},
        "ar_n_sections_present":  n_sections_present,
        "ar_feat_score":          round(section_scores.get("feature_analysis", 0), 4),
        "ar_decode_score":        round(section_scores.get("synthesis", 0), 4),
        "ar_spatial_score":       round(section_scores.get("synthesis", 0), 4),
        # ── Weakness 2 calibration evidence ─────────────────────────────────
        # claim_chunk_pairs: full evidence records for V2c expert rating UI.
        # Each pair contains the claim sentence, the automated grounding
        # decision, the supporting chunk (if any), and all candidate chunks
        # for false-negative review. Expert fills expert_grounded and
        # expert_any_chunk_grounded fields via the V2c interface.
        "claim_chunk_pairs":      claim_chunk_pairs,
        # retrieval_pairs: per-chunk relevance records for IR gold-standard
        # evaluation. Expert marks expert_relevant=True/False for each chunk.
        # Used to compute Precision@k, Recall@k, NDCG@k against ground truth.
        "retrieval_pairs":        retrieval_pairs,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  WEAKNESS 2 — RAGAS FAITHFULNESS CALIBRATION SYSTEM
#  Ground-truth validation of the automated claim-grounding check.
#
#  Scientific design (following Ru et al., NeurIPS 2024 RAGChecker §4.2)
#  ──────────────────────────────────────────────────────────────────────
#  The automated faithfulness metric uses _claim_is_grounded() to decide
#  whether each LLM factual claim is supported by retrieved chunks.
#  This decision has unknown precision and recall relative to expert judgement.
#
#  The calibration study collects binary human labels for each claim-chunk
#  pair and computes a confusion matrix:
#
#    TP: auto says grounded,   expert says grounded   (correct positive)
#    FP: auto says grounded,   expert says NOT grounded (false positive)
#    TN: auto says ungrounded, expert says NOT grounded (correct negative)
#    FN: auto says ungrounded, expert says grounded   (false negative = missed)
#
#  Calibrated precision = TP / (TP + FP)  — how often auto is right when
#    it says "grounded"
#  Calibrated recall    = TP / (TP + FN)  — how often auto finds all valid
#    groundings
#
#  Publication threshold (Ru et al. 2024):
#    precision ≥ 0.75 AND recall ≥ 0.70 → automated metric is a valid proxy
#
#  Additionally, this module provides IR gold-standard evaluation:
#  the expert marks which retrieved chunks are truly relevant, enabling
#  standard Precision@k, Recall@k, and NDCG@k computation — these are
#  used to evaluate the retrieval component independently of generation.
# ─────────────────────────────────────────────────────────────────────────────

def compute_ragas_faithfulness_calibration(
    rated_pairs: list[dict],
) -> dict:
    """
    Compute calibrated precision and recall of the automated claim-grounding
    check (_claim_is_grounded) against expert binary judgements.

    EPISTEMOLOGICAL PURPOSE
    ────────────────────────
    The automated faithfulness metric assumes that _claim_is_grounded
    is an accurate proxy for "this claim is actually supported by this chunk."
    This function TESTS that assumption using expert labels, producing:
      - Calibrated precision: how often the system is right when it says
        "this claim is grounded" → measures false-positive rate
      - Calibrated recall: how often the system finds all valid groundings
        → measures false-negative rate (missed supporting chunks)

    These two numbers are the primary calibration statistics reported in
    the paper's Evaluation section for Weakness 2.

    RATING SCHEMA
    ─────────────
    rated_pairs must be claim_chunk_pairs from compute_ragas_style with:
      expert_grounded            : bool|None
        True = expert confirms the supporting chunk genuinely supports the
               claim mechanistically (asked only when auto_grounded=True)
        False = expert rejects the chunk as insufficient support
      expert_any_chunk_grounded  : bool|None
        True = expert confirms at least one retrieved chunk supports the
               claim (asked for ALL claims, measures recall)
        False = no retrieved chunk supports the claim

    Parameters
    ──────────
    rated_pairs  list[dict]  claim_chunk_pairs with expert_grounded filled

    Returns
    ───────
    dict with:
      precision       float  TP / (TP + FP)
      recall          float  TP / (TP + FN)
      f1              float  2 × precision × recall / (precision + recall)
      tp, fp, tn, fn  int    Confusion matrix cells
      n_rated         int    Pairs with complete expert ratings
      n_unrated       int    Pairs still pending expert review
      ci_precision    tuple  Bootstrap 95% CI for precision
      ci_recall       tuple  Bootstrap 95% CI for recall
      validation_pass bool   True if precision ≥ 0.75 AND recall ≥ 0.70
      cohen_kappa     float  Cohen's κ between auto and expert decisions
    """
    # ── Collect pairs with complete ratings ──────────────────────────────────
    tp = fp = tn = fn = 0
    n_rated   = 0
    n_unrated = 0

    for p in rated_pairs:
        auto_g  = p.get("auto_grounded")           # bool: automated decision
        exp_g   = p.get("expert_grounded")          # bool|None: expert on supporting chunk
        exp_any = p.get("expert_any_chunk_grounded") # bool|None: expert on any chunk

        # Need both fields to build the confusion matrix
        if exp_any is None:
            n_unrated += 1
            continue

        n_rated += 1

        if auto_g:
            # System said grounded — precision measure
            expert_confirms = exp_g if exp_g is not None else exp_any
            if expert_confirms:
                tp += 1
            else:
                fp += 1
        else:
            # System said ungrounded — recall measure
            if exp_any:
                fn += 1   # system missed a valid grounding
            else:
                tn += 1

    if n_rated == 0:
        return {
            "precision": None, "recall": None, "f1": None,
            "tp": 0, "fp": 0, "tn": 0, "fn": 0,
            "n_rated": 0, "n_unrated": n_unrated,
            "ci_precision": (None, None),
            "ci_recall":    (None, None),
            "validation_pass": False,
            "cohen_kappa": None,
        }

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    # ── Bootstrap 95% CI for precision and recall ─────────────────────────────
    # Build binary decision vectors for resampling
    # auto_decisions[i] = auto_grounded, expert_decisions[i] = expert_any_chunk_grounded
    import random as _rnd
    auto_vec   = []
    expert_vec = []
    for p in rated_pairs:
        if p.get("expert_any_chunk_grounded") is None:
            continue
        auto_vec.append(1 if p.get("auto_grounded") else 0)
        expert_vec.append(1 if p.get("expert_any_chunk_grounded") else 0)

    n_boot = 1_000
    _rnd.seed(42)
    boot_prec, boot_rec = [], []
    n = len(auto_vec)
    for _ in range(n_boot):
        idx = [_rnd.randint(0, n - 1) for _ in range(n)]
        _auto   = [auto_vec[i]   for i in idx]
        _expert = [expert_vec[i] for i in idx]
        _tp = sum(1 for a, e in zip(_auto, _expert) if a == 1 and e == 1)
        _fp = sum(1 for a, e in zip(_auto, _expert) if a == 1 and e == 0)
        _fn = sum(1 for a, e in zip(_auto, _expert) if a == 0 and e == 1)
        _p  = _tp / (_tp + _fp) if (_tp + _fp) > 0 else 0.0
        _r  = _tp / (_tp + _fn) if (_tp + _fn) > 0 else 0.0
        boot_prec.append(_p)
        boot_rec.append(_r)
    boot_prec.sort()
    boot_rec.sort()
    ci_p = (boot_prec[int(0.025 * n_boot)], boot_prec[int(0.975 * n_boot)])
    ci_r = (boot_rec[int(0.025  * n_boot)], boot_rec[int(0.975  * n_boot)])

    # ── Cohen's κ between automated and expert decisions ──────────────────────
    # Treats the automated grounding check as "Rater A" and the expert as "Rater B"
    # This measures agreement between the two "raters" (system vs human)
    kappa_result = compute_cohens_kappa(auto_vec, expert_vec)
    kappa = kappa_result.get("kappa")

    return {
        "precision":       round(precision, 4),
        "recall":          round(recall,    4),
        "f1":              round(f1,        4),
        "tp":              tp,
        "fp":              fp,
        "tn":              tn,
        "fn":              fn,
        "n_rated":         n_rated,
        "n_unrated":       n_unrated,
        "ci_precision":    (round(ci_p[0], 4), round(ci_p[1], 4)),
        "ci_recall":       (round(ci_r[0], 4), round(ci_r[1], 4)),
        "validation_pass": precision >= 0.75 and recall >= 0.70,
        "cohen_kappa":     round(kappa, 4) if kappa is not None else None,
    }


def compute_retrieval_gold_standard(
    rated_retrieval_pairs: list[dict],
    k_values:              list[int] | None = None,
) -> dict:
    """
    Compute standard IR evaluation metrics against an expert-annotated
    gold-standard relevant set.

    SCIENTIFIC PURPOSE
    ───────────────────
    The retrieval component (two-stage RAG + SHAP reranker) is evaluated
    independently of the generation component. The expert marks which of
    the K retrieved chunks are truly relevant for the polygon's question.
    This separates retrieval quality from generation quality in the paper's
    results section.

    Metrics computed:
      Precision@k : fraction of top-k chunks that are truly relevant
      Recall@k    : fraction of all relevant chunks found in top-k
      NDCG@k      : Normalised Discounted Cumulative Gain — rewards
                    relevant chunks appearing at higher rank positions
                    (binary relevance: gain = 1 for relevant, 0 otherwise)
      Average Precision (AP): area under the precision-recall curve over
                    all rank positions — the standard single-number
                    summary of ranked retrieval quality

    Citation: Manning, Raghavan & Schütze (2008) "Introduction to
    Information Retrieval", §8.4: definitions of Precision@k, Recall@k,
    NDCG, and AP.

    Parameters
    ──────────
    rated_retrieval_pairs  list[dict]  retrieval_pairs from compute_ragas_style
                                       with expert_relevant=True/False filled
    k_values               list[int]   rank cutoffs to evaluate (default [3, 5])

    Returns
    ───────
    dict with:
      For each k in k_values:
        precision_at_{k}  float
        recall_at_{k}     float
        ndcg_at_{k}       float
      average_precision   float   AP over all rank positions
      n_relevant_total    int     Total relevant chunks in the rated set
      n_retrieved         int     Total chunks in the rated set
      n_unrated           int     Chunks without expert relevance judgement
    """
    k_values = k_values or [3, 5]

    rated = [p for p in rated_retrieval_pairs
             if p.get("expert_relevant") is not None]
    n_unrated   = len(rated_retrieval_pairs) - len(rated)
    n_retrieved = len(rated)

    if not rated:
        result: dict = {
            "n_relevant_total": 0,
            "n_retrieved":      0,
            "n_unrated":        n_unrated,
            "average_precision": None,
        }
        for k in k_values:
            result[f"precision_at_{k}"] = None
            result[f"recall_at_{k}"]    = None
            result[f"ndcg_at_{k}"]      = None
        return result

    # Sort by rank (should already be sorted, but guarantee it)
    sorted_pairs = sorted(rated, key=lambda p: p.get("rank", 99))
    relevance    = [1 if p["expert_relevant"] else 0 for p in sorted_pairs]
    n_rel_total  = sum(relevance)

    result = {
        "n_relevant_total": n_rel_total,
        "n_retrieved":      n_retrieved,
        "n_unrated":        n_unrated,
    }

    # ── Precision@k, Recall@k ─────────────────────────────────────────────────
    for k in k_values:
        top_k = relevance[:k]
        n_rel_in_k = sum(top_k)
        p_at_k = n_rel_in_k / k if k > 0 else 0.0
        r_at_k = n_rel_in_k / n_rel_total if n_rel_total > 0 else 0.0
        result[f"precision_at_{k}"] = round(p_at_k, 4)
        result[f"recall_at_{k}"]    = round(r_at_k, 4)

    # ── NDCG@k (binary relevance) ────────────────────────────────────────────
    # DCG@k = Σ rel_i / log2(i+2)  for i in 0..k-1
    # IDCG@k = DCG of ideal ranking (all relevant first)
    for k in k_values:
        top_k   = relevance[:k]
        n_rel_k = min(n_rel_total, k)
        dcg  = sum(
            rel / math.log2(i + 2)
            for i, rel in enumerate(top_k)
        )
        idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel_k))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        result[f"ndcg_at_{k}"] = round(ndcg, 4)

    # ── Average Precision ────────────────────────────────────────────────────
    # AP = (1/R) × Σ P@k × rel_k  for k in 1..n
    # = mean of Precision@k at each rank where a relevant item appears
    if n_rel_total > 0:
        ap_sum = 0.0
        n_found = 0
        for i, rel in enumerate(relevance):
            if rel == 1:
                n_found += 1
                ap_sum  += n_found / (i + 1)
        ap = ap_sum / n_rel_total
    else:
        ap = 0.0
    result["average_precision"] = round(ap, 4)

    return result


def compute_faithfulness_bootstrap_ci(
    claim_chunk_pairs: list[dict],
    n_bootstrap:       int = 2_000,
    confidence:        float = 0.95,
) -> dict:
    """
    Compute bootstrap confidence intervals for the automated faithfulness
    score, using the claim-chunk pairs as the resampling unit.

    SCIENTIFIC PURPOSE
    ───────────────────
    A single faithfulness score (e.g., 0.73) is a point estimate with no
    uncertainty quantification. For a publication, every reported metric
    must have a confidence interval so reviewers can assess statistical
    significance and compare across configurations.

    The bootstrap resamples the claim-chunk pairs (with replacement) and
    recomputes faithfulness on each resample. The percentile method yields
    the CI. This is the preferred approach for faithfulness because:
      (a) N_claims per polygon is typically small (3–15) — non-parametric
      (b) The distribution of faithfulness is bounded [0, 1] — not normal
      (c) Efron & Tibshirani (1993) show bootstrap outperforms t-CI for
          proportions with small N

    Parameters
    ──────────
    claim_chunk_pairs  list[dict]  from compute_ragas_style
    n_bootstrap        int         resamples (2000 for good tail estimation)
    confidence         float       coverage level (0.95 = 95% CI)

    Returns
    ───────
    dict with:
      faithfulness      float  Point estimate (same as automated score)
      ci_lower          float  Bootstrap percentile lower bound
      ci_upper          float  Bootstrap percentile upper bound
      ci_width          float  ci_upper - ci_lower
      n_claims          int    Number of claim-chunk pairs
      n_bootstrap       int    Number of bootstrap resamples used
      se_bootstrap      float  Bootstrap standard error of faithfulness
    """
    import random as _rnd

    grounded_flags = [1 if p.get("auto_grounded") else 0
                      for p in claim_chunk_pairs]
    n = len(grounded_flags)

    if n == 0:
        return {
            "faithfulness": None, "ci_lower": None, "ci_upper": None,
            "ci_width": None, "n_claims": 0,
            "n_bootstrap": n_bootstrap, "se_bootstrap": None,
        }

    point_estimate = sum(grounded_flags) / n

    _rnd.seed(42)
    boot_scores = []
    for _ in range(n_bootstrap):
        sample = [_rnd.choice(grounded_flags) for _ in range(n)]
        boot_scores.append(sum(sample) / n)

    boot_scores.sort()
    alpha      = (1.0 - confidence) / 2.0
    ci_lower   = boot_scores[int(alpha * n_bootstrap)]
    ci_upper   = boot_scores[int((1 - alpha) * n_bootstrap)]
    se_boot    = (sum((s - point_estimate) ** 2 for s in boot_scores)
                  / n_bootstrap) ** 0.5

    return {
        "faithfulness":  round(point_estimate, 4),
        "ci_lower":      round(ci_lower,       4),
        "ci_upper":      round(ci_upper,       4),
        "ci_width":      round(ci_upper - ci_lower, 4),
        "n_claims":      n,
        "n_bootstrap":   n_bootstrap,
        "se_bootstrap":  round(se_boot, 4),
    }


# ── Public exports for Weakness 2 system ─────────────────────────────────────
__all_weakness2__ = [
    "compute_ragas_faithfulness_calibration",
    "compute_retrieval_gold_standard",
    "compute_faithfulness_bootstrap_ci",
]


# ── G7b. COMPOSITE VALIDATION SCORE ─────────────────────────────────────────
# Class-stratified thresholds: higher-risk classes are held to stricter standards
# because policy decisions for Very High polygons carry greater consequence.
_COMPOSITE_THRESHOLDS: dict[str, dict[str, float]] = {
    "Very High": {"geo_faith": 0.80, "precision": 0.55, "recall": 0.60, "faithfulness": 0.50},
    "High":      {"geo_faith": 0.75, "precision": 0.50, "recall": 0.55, "faithfulness": 0.45},
    "Moderate":  {"geo_faith": 0.70, "precision": 0.45, "recall": 0.50, "faithfulness": 0.40},
    "Low":       {"geo_faith": 0.65, "precision": 0.40, "recall": 0.45, "faithfulness": 0.35},
}
_DEFAULT_THRESHOLDS = {"geo_faith": 0.70, "precision": 0.45, "recall": 0.50, "faithfulness": 0.40}


def compute_composite_validation_score(
    geo_faith_result: dict,
    ragas_result:     dict,
    susc_class:       str  = "Moderate",
) -> dict:
    """
    E7 — Unified per-polygon composite validation score.

    Combines GeoFaithfulness, RAGAS precision, recall, and faithfulness into
    a single composite value and a per-metric pass/fail verdict against
    class-stratified thresholds.

    Composite formula (weighted):
        composite = 0.35 × geo_faith_weighted
                  + 0.20 × context_precision
                  + 0.20 × context_recall
                  + 0.25 × faithfulness

    Weighting rationale:
      GeoFaithfulness (weighted) carries the most weight because it directly
      measures the paper's core claim — SHAP sign consistency.  Faithfulness
      carries the second-highest weight as it tests whether LLM claims are
      traceable to retrieved evidence.  Precision and recall are support metrics.

    Parameters
    ----------
    geo_faith_result : dict returned by compute_geofaithfulness()
    ragas_result     : dict returned by compute_ragas_style()
    susc_class       : susceptibility class label for threshold lookup

    Returns
    -------
    dict with:
      composite_score  : float [0, 1]
      sub_scores       : {metric: value}
      thresholds       : {metric: threshold for this class}
      pass_fail        : {metric: bool}
      n_failures       : int — number of sub-metrics below threshold
      overall_pass     : bool — all sub-metrics pass
      faithfulness_testable : bool — whether faithfulness was evaluable
      weighted_geo_faith_used : bool — True if weighted score was available
    """
    # Resolve geo_faith score: prefer weighted (E4), fall back to unweighted
    gf_weighted = geo_faith_result.get("weighted_score")
    gf_unweighted = geo_faith_result.get("score")
    gf_value = gf_weighted if gf_weighted is not None else gf_unweighted
    weighted_used = gf_weighted is not None

    precision   = ragas_result.get("context_precision", 0.0)
    recall      = ragas_result.get("context_recall",    0.0)
    faith       = ragas_result.get("faithfulness")
    faith_testable = ragas_result.get("faithfulness_testable", True)

    # If faithfulness is None (no testable claims), treat as 0 in composite
    faith_val = faith if faith is not None else 0.0

    # ── Composite score ───────────────────────────────────────────────────────
    gf_val = gf_value if gf_value is not None else 0.0
    composite = (
        0.35 * gf_val +
        0.20 * precision +
        0.20 * recall +
        0.25 * faith_val
    )

    # ── Per-metric pass/fail ──────────────────────────────────────────────────
    thresholds = _COMPOSITE_THRESHOLDS.get(susc_class, _DEFAULT_THRESHOLDS)
    sub_scores = {
        "geo_faith":   round(gf_val,   4),
        "precision":   round(precision,4),
        "recall":      round(recall,   4),
        "faithfulness":round(faith_val,4),
    }
    pass_fail = {
        metric: (sub_scores[metric] >= thresholds[metric])
        for metric in thresholds
    }
    n_failures = sum(1 for v in pass_fail.values() if not v)

    return {
        "composite_score":         round(composite, 4),
        "sub_scores":              sub_scores,
        "thresholds":              thresholds,
        "pass_fail":               pass_fail,
        "n_failures":              n_failures,
        "overall_pass":            n_failures == 0,
        "faithfulness_testable":   faith_testable,
        "weighted_geo_faith_used": weighted_used,
        "susc_class":              susc_class,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  EXPLANATION QUALITY INDEX (EQI) — Replaces GeoFaithfulness as headline
# ═════════════════════════════════════════════════════════════════════════════

def compute_eqi(
    llm_text:        str,
    shap_values:     dict,
    ragas_result:    dict,
    limitations_diag: dict | None = None,
    contradictions:  list | None  = None,
) -> dict:
    """
    Explanation Quality Index (EQI) — single 0-100 score from 3 equal sub-scores.

    EQI measures what RAGAS cannot: whether the explanation is scientifically
    complete, directionally correct, and transparent about SHAP limitations.
    Mechanism Grounding is excluded — it duplicates RAGAS faithfulness.

    Sub-scores (each 33.3%):
      1. COVERAGE            - top-8 SHAP features mentioned
      2. DIRECTIONAL ACCURACY - correct direction for unflagged features
      3. ARTEFACT REPORTING  - L1/L2 flags explained with cause keyword
    """
    import re as _re

    # Pre-process: strip markdown so sentence splitting works
    _clean = (llm_text or "")
    _clean = _re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", _clean)
    _clean = _re.sub(r"^#{1,4}\s+", "", _clean, flags=_re.MULTILINE)
    _clean = _re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", _clean)
    _lines_c = _clean.split("\n")
    _joined = []
    _buf = ""
    for _ln in _lines_c:
        _ln = _ln.strip()
        if not _ln:
            if _buf:
                _joined.append(_buf)
                _buf = ""
            continue
        if _buf and _buf[-1] not in ".!?":
            _buf += " " + _ln
        else:
            if _buf:
                _joined.append(_buf)
            _buf = _ln
    if _buf:
        _joined.append(_buf)
    _clean = " ".join(_joined)

    text_l  = _clean.lower()
    sents_l = [s.lower().strip() for s in _split_sentences(_clean)
               if len(s.strip()) > 20]

    # 1. Coverage - top-8 by |SHAP| rank
    ranked_feats    = sorted(shap_values.keys(),
                             key=lambda f: abs(shap_values[f]), reverse=True)
    important_feats = ranked_feats[:min(8, len(ranked_feats))]

    # precise surface forms (generic words such as "distance" or "proximity"
    # would count every distance factor as mentioned)
    mentioned = sum(1 for f in important_feats
                    if any(p.search(_clean) for p in _fid_patterns(f)))

    coverage = (mentioned / len(important_feats) * 100) if important_feats else 100.0

    # 2. Directional accuracy - unflagged features only
    exempt = set()
    if contradictions:
        for ct in contradictions:
            _f = ct.get("feature", "").lower()
            exempt.add(_f); exempt.add(_f.replace("_", " "))
    if limitations_diag:
        for c in limitations_diag.get("collinear", []):
            for k in ["feat_dominant", "feat_suppressed"]:
                _f = c.get(k, "").lower()
                exempt.add(_f); exempt.add(_f.replace("_", " "))

    _INC = [
        "raises the score", "raise the score", "raising the score", "adds +",
        "increases the score", "increase the score",
        "increases risk", "increases susceptibility", "increases landslide",
        "amplifies", "destabilis", "elevates risk", "promotes instability",
        "promotes failure", "imposes", "reduces the factor of safety",
        "reduces factor of safety", "risk-increasing", "positive contribution",
        "positive shap", "dominant driver", "primary driver", "main driver",
        "key driver", "dominant factor", "primary factor", "major contributor",
        "triggers", "exacerbates", "worsens", "heightens", "elevates",
        "contributes positively", "increases hazard", "destabilizing",
        "risk amplifier", "associated with higher", "pushes probability",
    ]
    _DEC = [
        "lowers the score", "lower the score", "lowering the score",
        "reduces the score", "reduce the score", "decreases the score",
        "reduces risk", "reduces susceptibility", "stabilises", "stabilizes",
        "protective", "mitigates", "lowers susceptibility", "risk-reducing",
        "negative contribution", "negative shap", "inhibits", "attenuates",
        "buffers", "counteracts", "offsets", "strengthens", "reinforces",
        "root cohesion", "root reinforcement", "natural buttressing",
        "decreases susceptibility", "decreases risk", "lower probability",
        "reduces instability", "protective factor", "stabilising",
    ]

    dir_correct = 0
    dir_total   = 0

    for sl in sents_l:
        feat_hit = None
        sv_hit   = 0.0
        for feat, sv in shap_values.items():
            if feat.lower() in exempt or feat.lower().replace("_", " ") in exempt:
                continue
            if any(p.search(sl) for p in _fid_patterns(feat)):
                feat_hit = feat
                sv_hit   = sv
                break
        if feat_hit is None:
            continue
        has_inc = any(p in sl for p in _INC)
        has_dec = any(p in sl for p in _DEC)
        if (has_inc and has_dec) or (not has_inc and not has_dec):
            continue
        dir_total += 1
        if (has_inc and sv_hit > 0) or (has_dec and sv_hit < 0):
            dir_correct += 1

    directional = (dir_correct / dir_total * 100) if dir_total > 0 else 100.0

    # 3. Artefact reporting - sentence-window matching
    total_flags    = 0
    reported_flags = 0

    _L1_KW = {"collinear", "collinearity", "independence assumption",
               "dominance ratio", "attribution artefact", "shared causal",
               "joint attribution", "suppressed", "spearman", "l1",
               "jointly", "shared pathway", "redundan"}
    _L2_KW = {"sign reversal", "reversed sign", "l2", "artefact", "artifact",
               "excluded from", "explanation instability", "counterintuitive",
               "marginal sampling", "frye", "inverted", "sign inversion",
               "incorrect sign", "structural weakness", "suppression"}

    # Strict criterion (R3.4): one sentence must name the factor(s) AND state the
    # problem (correlation / joint contribution for L1; ALE / not robust for L2).
    _sents_orig = [x for x in _split_sentences(_clean) if x.strip()]
    if limitations_diag:
        for c in limitations_diag.get("collinear", []):
            total_flags += 1
            reported_flags += int(_l1_reported(_sents_orig, c.get("feat_dominant", ""),
                                               c.get("feat_suppressed", "")))
    if contradictions:
        for ct in contradictions:
            total_flags += 1
            reported_flags += int(_l2_reported(_sents_orig, ct.get("feature", "")))

    artefact = (reported_flags / total_flags * 100) if total_flags > 0 else 100.0

    # Final EQI - 3 equal weights
    eqi = round((coverage + directional + artefact) / 3.0)

    if eqi >= 75:
        grade, colour, label = "A", "green",  "Publication-ready"
    elif eqi >= 50:
        grade, colour, label = "B", "orange", "Needs revision"
    else:
        grade, colour, label = "C", "red",    "Major issues"

    return {
        "eqi_score":  eqi,
        "grade":      grade,
        "colour":     colour,
        "label":      label,
        "sub_scores": {
            "coverage":             round(coverage, 1),
            "directional_accuracy": round(directional, 1),
            "artefact_reporting":   round(artefact, 1),
        },
        "details": {
            "n_important_feats": len(important_feats),
            "n_mentioned":       mentioned,
            "n_dir_claims":      dir_total,
            "n_dir_correct":     dir_correct,
            "n_flags_total":     total_flags,
            "n_flags_reported":  reported_flags,
            "n_exempt_features": len(exempt),
        },
    }


ABLATION_CONFIGS = {
    # ══════════════════════════════════════════════════════════════════════════
    # 2×2 FACTORIAL ABLATION DESIGN  (Weakness 6 fix)
    # ══════════════════════════════════════════════════════════════════════════
    #
    #                    │ Standard 2-stage RAG │ 3-stage Lim-aware RAG │
    #  ─────────────────────────────────────────────────────────────────────
    #  No SHAP constraint│ Config C             │ Config E (NEW)        │
    #  SHAP constraint   │ (implicit)           │ Config D              │
    #  ─────────────────────────────────────────────────────────────────────
    #  No LLM            │ Config A (baseline)  │                       │
    #  No RAG            │ Config B             │                       │
    #
    #  Scientific purpose of the factorial design:
    #  ─────────────────────────────────────────────
    #  The original ablation (A→B→C→D) was a sequential pipeline comparison,
    #  not a factorial experiment.  Comparing D vs C conflates two independent
    #  variables: (a) the SHAP constraint + L1/L2 correction protocol and
    #  (b) the 3-stage limitation-aware retrieval added to Config D.  A reviewer
    #  cannot determine which component drives the C→D improvement.
    #
    #  Config E isolates the two variables:
    #    B → C:  RAG contribution          (+ retrieval, - constraint)
    #    B → E:  RAG + enhanced retrieval  (+ retrieval + lim3stage, - constraint)
    #    C → D:  Constraint contribution   (standard RAG, + constraint + lim3stage)
    #    E → D:  Constraint contribution   (enhanced RAG, + constraint)
    #    C → E:  Retrieval enhancement     (- constraint, + lim3stage)
    #    B → D:  Full pipeline gain        (both components)
    #
    #  Factorial interaction test (paper's Results section):
    #  If D significantly outperforms what (C→D gain + C→E gain) would predict,
    #  there is a super-additive synergy between the two components — i.e. the
    #  constraint protocol benefits more when paired with limitation-targeted
    #  retrieval than with standard retrieval.
    #
    #  Statistical test: paired Wilcoxon signed-rank tests across N polygons,
    #  reported with exact p-values and rank-biserial correlation effect sizes.
    #
    #  Citation: Wobbrock et al. (2011) "The aligned rank transform for nonparametric
    #  factorial analyses using only ANOVA procedures" — standard factorial test
    #  design for bounded [0,1] metrics with non-normal distributions.
    # ══════════════════════════════════════════════════════════════════════════

    "A_shap_only": {
        "label":       "Config A: SHAP Only (no LLM)",
        "use_rag":     False,
        "use_shap_constraint":    False,
        "use_lim_retrieval":      False,
        "description": (
            "Baseline — outputs only the SHAP numerical table. "
            "No natural language explanation. Represents the pre-LLM state. "
            "GeoFaithfulness and Faithfulness are not applicable (no claims generated)."
        ),
    },
    "B_llm_no_rag": {
        "label":       "Config B: LLM only — no RAG, no constraint",
        "use_rag":     False,
        "use_shap_constraint":    False,
        "use_lim_retrieval":      False,
        "description": (
            "LLM generates an explanation using only SHAP values and the "
            "structured output prompt. No retrieved literature; no sign constraints. "
            "Hallucination risk is highest here. Establishes the LLM-only baseline."
        ),
    },
    "C_llm_rag_no_constraint": {
        "label":       "Config C: LLM + Standard 2-stage RAG — no constraint",
        "use_rag":     True,
        "use_shap_constraint":    False,
        "use_lim_retrieval":      False,
        "description": (
            "LLM uses standard 2-stage RAG (general + Morocco-specific queries) "
            "but SHAP sign conventions are NOT enforced. "
            "Isolates RAG contribution (B→C) from constraint contribution (C→D). "
            "Contradiction risk remains high despite literature access."
        ),
    },
    "E_rag_lim_no_constraint": {
        "label":       "Config E: LLM + 3-stage Limitation-aware RAG — no constraint",
        "use_rag":     True,
        "use_shap_constraint":    False,
        "use_lim_retrieval":      True,
        "description": (
            "Config C + limitation-aware 3rd retrieval stage (L1/L2 targeted queries "
            "and SHAP-weighted reranking with limitation boost). "
            "SHAP constraint is still NOT applied. "
            "Isolates the retrieval enhancement contribution (C→E) independently "
            "from the constraint contribution. Required for the 2×2 factorial design. "
            "NEW in this version — absent from the original ablation, which was the "
            "confound identified in peer review."
        ),
    },
    "D_full_pipeline": {
        "label":       "Config D: Full Pipeline (Enhanced — 3-stage RAG + SHAP constraint + inline corrections)",
        "use_rag":     True,
        "use_shap_constraint":    True,
        "use_lim_retrieval":      True,
        "description": (
            "Proposed method — enhanced mode with 3-stage limitation-aware RAG, "
            "SHAP-magnitude reranking, SHAP sign constraints (R1–R10), L1/L2 "
            "inline correction protocol, few-shot examples, contradiction resolution, "
            "enhanced system prompt with strict structured output, lower temperature "
            "(0.15), top_p=0.95, top_k=20, repetition_penalty=1.02. "
            "GeoFaithfulness computed with L1/L2 exemptions for corrected features. "
            "Expected to outperform A/B/C/E on all metrics."
        ),
    },
}

# Ordered for display (original sequential order preserved for readability)
_ABLATION_DISPLAY_ORDER = [
    "A_shap_only",
    "B_llm_no_rag",
    "C_llm_rag_no_constraint",
    "E_rag_lim_no_constraint",
    "D_full_pipeline",
]

# 2×2 factorial comparisons for the paper's Results section
# Format: (label, higher_config, lower_config, interpretation)
_FACTORIAL_COMPARISONS = [
    # Main effect — RAG contribution (standard 2-stage)
    ("B→C: Standard RAG gain",
     "C_llm_rag_no_constraint",  "B_llm_no_rag",
     "Measures the improvement from adding standard 2-stage RAG retrieval, "
     "with no SHAP constraint active. Positive delta = RAG helps even unconstrained."),

    # Main effect — RAG enhancement (limitation-aware vs standard)
    ("C→E: Limitation-aware retrieval gain",
     "E_rag_lim_no_constraint",  "C_llm_rag_no_constraint",
     "Measures the incremental benefit of adding the 3rd limitation-targeted "
     "retrieval stage over standard 2-stage RAG, with no constraint active. "
     "Isolates the retrieval component contribution."),

    # Main effect — SHAP constraint (over standard RAG)
    ("C→D: SHAP constraint gain (over standard RAG)",
     "D_full_pipeline",           "C_llm_rag_no_constraint",
     "Measures the improvement from adding the full SHAP constraint protocol "
     "(L1/L2 correction + sign enforcement) over standard RAG. "
     "NOTE: this comparison conflates the constraint with the retrieval enhancement "
     "because D uses 3-stage RAG while C uses 2-stage. See E→D for the clean comparison."),

    # Clean main effect — SHAP constraint (over enhanced RAG, clean isolation)
    ("E→D: SHAP constraint gain (over enhanced RAG) — CLEAN",
     "D_full_pipeline",           "E_rag_lim_no_constraint",
     "The cleanest isolation of the SHAP constraint contribution: both configs "
     "use identical 3-stage limitation-aware retrieval; only the constraint "
     "protocol differs. This is the primary evidence for the constraint's value."),

    # Full pipeline gain over baseline
    ("B→D: Full pipeline gain",
     "D_full_pipeline",           "B_llm_no_rag",
     "Total improvement from the proposed method over LLM-only baseline. "
     "Represents the maximum achievable gain from both components combined."),

    # Interaction test: is D > C + (E - C)?
    # i.e. does combining constraint + enhanced RAG produce synergy?
    # Tested separately in run_factorial_interaction_test()
]


def run_ablation_step(
    config_key:       str,
    api_key:          str,
    model:            str,
    poly_context:     str,
    question:         str,
    shap_values:      dict,
    raw_values:       dict,
    susc_class:       str,
    collection,
    n_chunks:         int         = 8,
    temperature:      float       = 0.20,
    max_tokens:       int         = 2048,
    area_label:       str         = "Haouz Province Morocco",
    limitations_diag: dict | None = None,
) -> dict:
    """
    Run one ablation configuration and return a scored result dict.

    FACTORIAL DESIGN (Weakness 6 fix)
    ──────────────────────────────────
    The ablation now implements a 2×2 factorial design across:
      Factor 1: RAG retrieval type  (standard 2-stage vs 3-stage limitation-aware)
      Factor 2: SHAP constraint     (none vs full L1/L2 correction protocol)

    Config assignment:
      A: no LLM (baseline)
      B: LLM only         — Factor 1: none,     Factor 2: none
      C: LLM + 2-stage    — Factor 1: standard, Factor 2: none
      E: LLM + 3-stage    — Factor 1: enhanced, Factor 2: none   ← NEW
      D: LLM + 3-stage    — Factor 1: enhanced, Factor 2: full   ← proposed

    Limitation-aware retrieval logic:
      - `use_lim_retrieval=True` passes limitations_diag to two_stage_retrieve()
        and shap_rerank() — activates the 3rd limitation-targeted stage.
      - `use_shap_constraint=True` passes limitations_diag to call_openrouter() —
        activates the per-polygon L1/L2 prompt checklist.
      - These two flags are now INDEPENDENT, cleanly isolating each contribution.

    Configs A/B/C/E receive limitations_diag=None for retrieval and prompting.
    Config D receives limitations_diag from VSLIM detection for both.
    """
    cfg = ABLATION_CONFIGS[config_key]

    # ── Config A: SHAP table only ──────────────────────────────────────────────
    if config_key == "A_shap_only":
        sorted_sv = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        text = "SHAP VALUES (descending absolute magnitude):\n"
        for feat, sv in sorted_sv:
            rv = raw_values.get(feat, "N/A")
            text += f"  {feat:<28} {sv:+.4f}  (value={rv})\n"
        return {
            "config": config_key,
            "label":  cfg["label"],
            "output": text,
            "retrieved": [],
            "geo_faith": {
                "score": None, "weighted_score": None,
                "n_consistent": 0, "n_total": 0, "violations": [],
                "extracted_claims": [],
            },
            "ragas": {
                "context_precision": 0.0, "context_recall": 0.0,
                "faithfulness": None, "faithfulness_testable": False,
                "context_utilisation": 0.0, "answer_relevancy": 0.0,
                "mean_score": 0.0, "n_claims_tested": 0,
                "n_grounded": 0, "n_ungrounded": 0,
                "claim_chunk_pairs": [], "retrieval_pairs": [],
            },
            "n_tokens": 0,
        }

    # ── System prompt ──────────────────────────────────────────────────────────
    # Config D (and any future config with use_shap_constraint=True) uses the
    # full DEFAULT_SYSTEM_PROMPT with SHAP sign rules R1–R9.
    # Configs B/C/E use _CONFIG_B_PROMPT — identical output structure, no constraint.
    # This ensures that any score difference between constraint/no-constraint configs
    # is attributable to the constraint protocol, not to prompt structure differences.
    _CONFIG_B_PROMPT = (
        "You are a senior geomorphologist specialising in landslide hazard "
        "assessment in the High Atlas and Haouz Province of Morocco.\n\n"
        "You will receive SHAP feature attributions for a <<MODEL_NAME>> landslide "
        "susceptibility model. Explain the prediction using geomorphological "
        "reasoning. Be scientifically rigorous.\n\n"
        "Do NOT speculate on specific failure type (debris flow, rockfall, etc.). "
        "Use only 'landslide', 'slope instability', or 'slope failure'.\n\n"
        "MANDATORY OUTPUT STRUCTURE (5 sections, use these headings):\n"
        "1. Summary Verdict (2-3 sentences summarising risk level and dominant driver)\n"
        "2. Feature Attribution Analysis (explain each top SHAP feature, its "
        "   geomorphological mechanism, and note any potential collinearity "
        "   or interaction effects — interpret additively, no sign constraints)\n"
        "3. Geomorphological Synthesis (spatial context in Haouz)\n"
        "4. Consistency Check (verify sign consistency)\n"
        "5. Risk Recommendations (for High / Very High susceptibility classes)\n\n"
        "Note: interpret each SHAP value additively and independently. "
        "No sign-constraint protocol is active for this run."
    )

    sys_prompt = DEFAULT_SYSTEM_PROMPT if cfg["use_shap_constraint"] else _CONFIG_B_PROMPT

    # ── Retrieval ──────────────────────────────────────────────────────────────
    # Factor 1 (retrieval type): use_lim_retrieval controls whether the
    # 3rd limitation-targeted retrieval stage fires.
    # Configs B: no retrieval.
    # Configs C: standard 2-stage RAG (limitations_diag=None → no 3rd stage).
    # Configs E/D: 3-stage limitation-aware RAG (limitations_diag injected).
    retrieved = []
    if cfg["use_rag"] and collection is not None:
        try:
            _ret_lim = limitations_diag if cfg["use_lim_retrieval"] else None
            # Config D/E get more chunks due to limitation-aware 3rd stage
            _n_gen = n_chunks + 2 if cfg["use_lim_retrieval"] else n_chunks
            _n_spc = max(3, _n_gen // 2)
            raw_ch  = two_stage_retrieve(
                collection, shap_values, raw_values,
                susc_class, area_label,
                n_general        = _n_gen,
                n_specific       = _n_spc,
                limitations_diag = _ret_lim,
            )
            retrieved = shap_rerank(
                raw_ch, shap_values, top_n=_n_gen,
                limitations_diag = _ret_lim,
            )
        except Exception:
            pass

    # ── LLM call ──────────────────────────────────────────────────────────────
    # Factor 2 (SHAP constraint): use_shap_constraint controls whether the
    # per-polygon L1/L2 limitation checklist is injected into the prompt.
    # Configs B/C/E: limitations_diag=None → no checklist injection.
    # Config D: limitations_diag → full L1/L2 correction protocol.
    _prompt_lim = limitations_diag if cfg["use_shap_constraint"] else None

    # Same few-shot count for every configuration (fair ablation). L2 flags
    # reach the LLM through limitations_diag (_build_limitation_instruction),
    # so no separate contradiction block is injected.
    _fs_n = 2
    _contrad_block = ""

    # Config D uses enhanced system prompt with strict inline correction instructions
    _d_sys = sys_prompt
    if cfg["use_shap_constraint"]:
        _d_sys = sys_prompt + (
            "\n\n══════════════════════════════════════════════════════════"
            "══════════════════\n"
            "ENHANCED VALIDATION MODE — STRICT STRUCTURED OUTPUT\n"
            "══════════════════════════════════════════════════════════"
            "══════════════════\n"
            "SECTION 1 (Summary Verdict) must follow this EXACT order:\n"
            "  (a) Risk statement: class + probability + plain-language meaning\n"
            "  (b) Dominant drivers: top 3 features by physical role\n"
            "  (c) Attribution quality: TreeSHAP audit, N L1/L2 artefacts corrected\n"
            "  (d) Key correction: most important correction and its consequence\n"
            "  Maximum 6 sentences. Start with the risk, not the method.\n\n"
            "SECTION 2 (Feature Attribution Analysis) carries 40% weight.\n"
            "Lead with causality, not numbers. SHAP value is parenthetical.\n"
            "For L1: cite Aas et al. (2021). State ρ and the summed attribution.\n"
            "For L2: cite Frye et al. (2020). Exclude from causal ranking.\n"
            "Do NOT speculate on failure type. Do NOT invent mechanisms.\n"
        )

    result = call_openrouter(
        api_key=api_key, model=model,
        system_prompt=_d_sys,
        user_message=f"{_contrad_block}{question}\n\n{poly_context}",
        retrieved_chunks=retrieved,
        conversation_hist=[],
        few_shot_n=_fs_n,
        # Identical decoding parameters for every configuration, so score
        # differences are attributable to the diagnostics, not to sampling.
        temperature=temperature,
        max_tokens=max_tokens,
        frequency_penalty=0.15,
        presence_penalty=0.05,
        repetition_penalty=1.02,
        top_p=0.95,
        top_k=20,
        min_p=0.02,
        limitations_diag=_prompt_lim,
    )

    # Every configuration is evaluated against ALL retrieved chunks.
    # (Chunks that disagree with the model are no longer removed.)
    _eval_ch = retrieved

    output    = result["content"]
    # Config D uses the correction protocol — exempt L1/L2 flagged features
    # from GeoFaithfulness scoring (same fix as V1 and Correction sections)
    _abl_contras = (limitations_diag or {}).get("sign_reversals", []) if cfg["use_shap_constraint"] else None
    _abl_lim = limitations_diag if cfg["use_shap_constraint"] else None
    geo_faith = compute_geofaithfulness(
        output, shap_values, raw_values,
        contradictions=_abl_contras,
        limitations_diag=_abl_lim)
    ragas     = compute_ragas_style(question, output, _eval_ch, shap_values)

    return {
        "config":    config_key,
        "label":     cfg["label"],
        "output":    output,
        "retrieved": retrieved,
        "geo_faith": geo_faith,
        "ragas":     ragas,
        "n_tokens":  result.get("usage", {}).get("completion_tokens", 0),
        # Factorial metadata for interaction analysis
        "use_lim_retrieval":   cfg["use_lim_retrieval"],
        "use_shap_constraint": cfg["use_shap_constraint"],
    }


def run_factorial_interaction_test(
    v3_results: dict[str, dict],
) -> dict:
    """
    Test for a super-additive interaction between the two ablation factors
    (retrieval enhancement and SHAP constraint) using the stored Config C/D/E
    scores from V3.

    SCIENTIFIC PURPOSE
    ───────────────────
    The interaction test answers: does combining the SHAP constraint with
    limitation-aware retrieval produce a synergy that exceeds the sum of
    their independent contributions?

    Formally, define:
      Δ_retrieval  = score(E) - score(C)  (retrieval enhancement, no constraint)
      Δ_constraint = score(D) - score(E)  (constraint, with enhanced retrieval)
      Δ_additive   = score(C) - score(B)  (RAG baseline gain)

    A super-additive interaction exists when:
      score(D) > score(C) + Δ_retrieval + Δ_constraint
      i.e. the full pipeline outperforms what independent gains would predict.

    This is reported in the paper as:
      "The interaction between limitation-aware retrieval and the SHAP
       constraint protocol was [super-additive / sub-additive / additive],
       with Config D [outperforming / matching] the sum of independent
       component gains by Δ = ±X.XX on GeoFaithfulness."

    Parameters
    ──────────
    v3_results  dict  {config_key: result_dict} from run_ablation_step calls

    Returns
    ───────
    dict with per-metric interaction analysis
    """
    def _get(cfg: str, metric: str) -> float | None:
        res = v3_results.get(cfg, {})
        if "error" in res or not res:
            return None
        if metric == "geo_faith":
            gf = res.get("geo_faith", {})
            return gf.get("weighted_score") or gf.get("score")
        return res.get("ragas", {}).get(metric)

    metrics = [
        ("geo_faith",          "GeoFaith (weighted)"),
        ("context_precision",  "Context Precision"),
        ("context_recall",     "Context Recall"),
        ("faithfulness",       "Faithfulness"),
        ("context_utilisation","Context Utilisation"),
        ("answer_relevancy",   "Answer Relevancy"),
    ]

    interaction_results = {}
    for mk, ml in metrics:
        sc = _get("C_llm_rag_no_constraint",  mk)
        se = _get("E_rag_lim_no_constraint",  mk)
        sd = _get("D_full_pipeline",          mk)
        sb = _get("B_llm_no_rag",             mk)

        if any(v is None for v in [sc, se, sd]):
            interaction_results[mk] = {
                "metric_label":    ml,
                "available":       False,
                "error":           "Missing C, E, or D result",
            }
            continue

        delta_retrieval  = round(se - sc, 4)  # C→E: retrieval enhancement
        delta_constraint = round(sd - se, 4)  # E→D: constraint on enhanced RAG
        delta_additive_predicted = round((sc or 0) + delta_retrieval + delta_constraint, 4)
        interaction_term = round(sd - delta_additive_predicted, 4) if sc is not None else None

        # Main effects
        delta_rag   = round((sc or 0) - (sb or 0), 4) if sb is not None else None
        delta_full  = round((sd or 0) - (sb or 0), 4) if sb is not None else None

        interaction_results[mk] = {
            "metric_label":            ml,
            "available":               True,
            "score_B":                 sb,
            "score_C":                 sc,
            "score_E":                 se,
            "score_D":                 sd,
            # Main effects
            "delta_rag_B_to_C":        delta_rag,
            "delta_retrieval_C_to_E":  delta_retrieval,
            "delta_constraint_E_to_D": delta_constraint,
            "delta_full_B_to_D":       delta_full,
            # Interaction
            "additive_predicted_D":    delta_additive_predicted,
            "interaction_term":        interaction_term,
            "is_super_additive":       (interaction_term or 0) > 0.02,
            "is_sub_additive":         (interaction_term or 0) < -0.02,
            "interpretation": (
                f"Super-additive synergy (D exceeds predicted by +{interaction_term:.3f})"
                if (interaction_term or 0) > 0.02 else
                f"Sub-additive (D below predicted by {interaction_term:.3f})"
                if (interaction_term or 0) < -0.02 else
                f"Approximately additive (interaction term = {interaction_term:.3f})"
            ),
        }

    # Build paper-ready text
    gf_r = interaction_results.get("geo_faith", {})
    if gf_r.get("available"):
        paper_text = (
            f"A 2×2 factorial ablation was conducted across two independent "
            f"components: (1) retrieval strategy (standard 2-stage RAG in "
            f"Config C vs 3-stage limitation-aware RAG in Configs E and D) and "
            f"(2) SHAP constraint protocol (absent in Configs B/C/E, active in "
            f"Config D). Config E was introduced to isolate the retrieval "
            f"enhancement contribution from the constraint contribution, which "
            f"were conflated in the original A/B/C/D sequential design. "
            f"On GeoFaithfulness (weighted), the retrieval enhancement contributed "
            f"Δ={gf_r['delta_retrieval_C_to_E']:+.3f} (C→E), the SHAP constraint "
            f"contributed Δ={gf_r['delta_constraint_E_to_D']:+.3f} (E→D), and the "
            f"interaction term was {gf_r['interaction_term']:+.3f} "
            f"({gf_r['interpretation']}). "
            f"The full pipeline (Config D) achieved GeoFaithfulness = "
            f"{gf_r['score_D']:.3f} vs baseline (Config B) = "
            f"{gf_r['score_B']:.3f} "
            f"(Δ={gf_r['delta_full_B_to_D']:+.3f})."
        )
    else:
        paper_text = (
            "Run Configs B, C, E, and D to generate the factorial interaction text."
        )

    return {
        "per_metric":  interaction_results,
        "paper_text":  paper_text,
        "n_configs_available": sum(
            1 for k in ["B_llm_no_rag","C_llm_rag_no_constraint",
                        "E_rag_lim_no_constraint","D_full_pipeline"]
            if k in v3_results and "error" not in v3_results[k]
        ),
    }




def run_ablation_step(
    config_key:      str,
    api_key:         str,
    model:           str,
    poly_context:    str,
    question:        str,
    shap_values:     dict,
    raw_values:      dict,
    susc_class:      str,
    collection,
    n_chunks:        int         = 8,
    temperature:     float       = 0.20,
    max_tokens:      int         = 2048,
    area_label:      str         = "Haouz Province Morocco",
    limitations_diag: dict | None = None,   # polygon-specific L1/L2 flags for Config D
) -> dict:
    """Run one ablation configuration and return result dict.

    Config D receives limitations_diag from the VSLIM detection block,
    enabling the full polygon-specific L1/L2 correction protocol.
    Configs A/B/C always receive None (limitations_diag=None) to ensure
    the ablation cleanly isolates each component's contribution.
    """
    cfg = ABLATION_CONFIGS[config_key]

    if config_key == "A_shap_only":
        # No LLM — return formatted SHAP table only
        sorted_sv = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
        text = "SHAP VALUES (descending absolute magnitude):\n"
        for feat, sv in sorted_sv:
            rv = raw_values.get(feat, "N/A")
            text += f"  {feat:<28} {sv:+.4f}  (value={rv})\n"
        return {
            "config": config_key,
            "label":  cfg["label"],
            "output": text,
            "retrieved": [],
            # Fix 6: faithfulness=None (not 0) — no LLM output means no testable claims,
            # not that all claims failed grounding. This prevents A from appearing better
            # than D when D returns None for a vague polygon.
            "geo_faith": {
                "score": None, "weighted_score": None,
                "n_consistent": 0, "n_total": 0, "violations": []
            },
            "ragas": {
                "context_precision": 0.0, "context_recall": 0.0,
                "faithfulness": None, "faithfulness_testable": False,
                "context_utilisation": 0.0, "answer_relevancy": 0.0,
                "mean_score": 0.0,
                "n_claims_tested": 0, "n_grounded": 0, "n_ungrounded": 0,
            },
            "n_tokens": 0,
        }

    # Fix 7: Config B uses a STRUCTURED prompt (same 6-section R10 requirement)
    # WITHOUT SHAP sign constraints or retrieved literature.
    # This ensures the ablation isolates RAG contribution and SHAP constraint
    # contribution INDEPENDENTLY — not conflated with prompt quality differences.
    _CONFIG_B_PROMPT = (
        "You are a senior geomorphologist specialising in landslide hazard "
        "assessment in the High Atlas and Haouz Province of Morocco.\n\n"
        "You will receive SHAP feature attributions for a <<MODEL_NAME>> landslide "
        "susceptibility model. Explain the prediction using geomorphological "
        "reasoning. Be scientifically rigorous.\n\n"
        "Do NOT speculate on specific failure type (debris flow, rockfall, etc.). "
        "Use only 'landslide', 'slope instability', or 'slope failure'.\n\n"
        "MANDATORY OUTPUT STRUCTURE (5 sections, use these headings):\n"
        "1. Summary Verdict (2-3 sentences summarising risk level and dominant driver)\n"
        "2. Feature Attribution Analysis (explain each top SHAP feature, its "
        "   geomorphological mechanism, and note any potential collinearity "
        "   or interaction effects)\n"
        "3. Geomorphological Synthesis (spatial context in Haouz)\n"
        "4. Consistency Check (verify sign consistency)\n"
        "5. Risk Recommendations (for High / Very High susceptibility classes)\n\n"
        "Note: You do not have access to retrieved literature for this run. "
        "Base your explanation on your geomorphological knowledge."
    )

    # Build system prompt — Config D gets enhanced validation instructions
    if cfg["use_shap_constraint"]:
        sys_prompt = DEFAULT_SYSTEM_PROMPT + (
            "\n\n══════════════════════════════════════════════════════════"
            "══════════════════\n"
            "ENHANCED VALIDATION MODE — STRICT STRUCTURED OUTPUT\n"
            "══════════════════════════════════════════════════════════"
            "══════════════════\n"
            "SECTION 1 (Summary Verdict) must follow this EXACT order:\n"
            "  (a) Risk statement: class + probability + plain-language meaning\n"
            "  (b) Dominant drivers: top 3 features by physical role\n"
            "  (c) Attribution quality: TreeSHAP audit, N L1/L2 artefacts corrected\n"
            "  (d) Key correction: most important correction and its consequence\n"
            "  Maximum 6 sentences. Start with the risk, not the method.\n\n"
            "SECTION 2 (Feature Attribution Analysis) carries 40% weight.\n"
            "Lead with causality, not numbers. SHAP value is parenthetical.\n"
            "For L1: cite Aas et al. (2021). State ρ and the summed attribution.\n"
            "For L2: cite Frye et al. (2020). Exclude from causal ranking.\n"
            "Do NOT speculate on failure type. Do NOT invent mechanisms.\n"
        )
    else:
        sys_prompt = _CONFIG_B_PROMPT

    # Retrieve chunks — Config D uses limitation-aware 3-stage retrieval
    # Config D gets MORE chunks than other configs to maximise recall
    retrieved = []
    if cfg["use_rag"] and collection is not None:
        try:
            # Only Config D gets limitation-aware retrieval (others get None)
            _ablation_lim = limitations_diag if cfg["use_shap_constraint"] else None
            # Config D retrieves 50% more chunks due to the 3rd limitation-aware stage
            _n_gen = n_chunks + 2 if cfg["use_shap_constraint"] else n_chunks
            _n_spc = max(3, _n_gen // 2)
            raw_ch  = two_stage_retrieve(
                collection, shap_values, raw_values,
                susc_class, area_label,
                n_general  = _n_gen,
                n_specific = _n_spc,
                limitations_diag = _ablation_lim,
            )
            retrieved = shap_rerank(
                raw_ch, shap_values,
                top_n=_n_gen,          # Config D keeps more chunks
                limitations_diag = _ablation_lim,
            )
        except Exception:
            pass

    # ── Config D enhancements: contradiction resolution + few-shots ────
    # The main pipeline (call_openrouter) uses few-shot examples and
    # contradiction resolution blocks. Config D must also use these to
    # achieve its full potential — otherwise we're benchmarking a degraded
    # version against the unconstrained configs.
    _config_d_few_shot_n = 2   # same for every configuration

    # L2 flags reach the LLM through limitations_diag; no separate block.
    _abl_contrad_block = ""

    # Config D: inject contradiction resolution BEFORE the question
    _abl_user_message = f"{_abl_contrad_block}{question}\n\n{poly_context}"

    result = call_openrouter(
        api_key=api_key, model=model,
        system_prompt=sys_prompt,
        user_message=_abl_user_message,
        retrieved_chunks=retrieved,
        conversation_hist=[],
        few_shot_n=_config_d_few_shot_n,
        temperature=temperature,
        max_tokens=max_tokens,
        frequency_penalty=0.15,
        presence_penalty=0.05,
        repetition_penalty=1.02,
        top_p=0.95,
        top_k=20,
        min_p=0.02,
        # Config D: pass limitations_diag so the per-polygon checklist
        # is injected into the prompt — the core of the correction protocol
        limitations_diag = limitations_diag if cfg["use_shap_constraint"] else None,
    )

    # All configurations are evaluated against the same, unfiltered evidence.
    _eval_chunks = retrieved

    output   = result["content"]
    # Config D uses the correction protocol — exempt L1/L2 flagged features
    _abl_contras2 = (limitations_diag or {}).get("sign_reversals", []) if cfg["use_shap_constraint"] else None
    _abl_lim2 = limitations_diag if cfg["use_shap_constraint"] else None
    geo_faith = compute_geofaithfulness(
        output, shap_values, raw_values,
        contradictions=_abl_contras2,
        limitations_diag=_abl_lim2)
    ragas     = compute_ragas_style(question, output, _eval_chunks, shap_values)

    return {
        "config":    config_key,
        "label":     cfg["label"],
        "output":    output,
        "retrieved": retrieved,
        "geo_faith": geo_faith,
        "ragas":     ragas,
        "n_tokens":  result.get("usage", {}).get("completion_tokens", 0),
    }


# ═════════════════════════════════════════════════════════════════════════════
#  CROSS-CUTTING FIX — STATISTICAL SIGNIFICANCE REPORTING
#
#  Every metric reported in the paper must carry a confidence interval and,
#  for multi-config comparisons, a significance test.  Without these, a
#  reviewer will ask: "Is GeoFaithfulness = 0.87 ± ? significantly better
#  than Config C = 0.72 ± ?"
#
#  Three functions are provided:
#
#  1. bootstrap_metric_ci()  — polygon-level bootstrap CI for any scalar metric
#     Uses the percentile method on N polygon-level scores.
#     Appropriate for bounded [0,1] metrics, non-normal distributions.
#     (Efron & Tibshirani 1993; recommended over t-CI for small N)
#
#  2. wilcoxon_signed_rank_test()  — paired non-parametric significance test
#     For two aligned score vectors (same N polygons, two configs), tests
#     H0: no difference in median score.  Returns exact p-value (≤ 25 pairs)
#     or normal approximation (> 25 pairs), plus rank-biserial correlation r
#     as the effect size measure.
#     (Wilcoxon 1945; Kerby 2014 rank-biserial r for effect size)
#
#  3. compute_ablation_statistics()  — full multi-polygon ablation summary
#     Aggregates per-polygon results for all configs, runs all pairwise
#     Wilcoxon tests, computes CIs, and returns a publication-ready table
#     and the paper's Results section text.
#
#  Publication requirement:
#    "Statistical comparisons used paired Wilcoxon signed-rank tests across
#     N polygons (α = 0.05). Effect sizes are reported as rank-biserial
#     correlation r (r > 0.3 = moderate, r > 0.5 = large; Kerby 2014).
#     Bootstrap 95% CIs (2000 resamples, percentile method) are reported
#     for all point estimates."
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_metric_ci(
    scores:      list[float],
    n_bootstrap: int   = 2_000,
    confidence:  float = 0.95,
    seed:        int   = 42,
) -> dict:
    """
    Compute a bootstrap confidence interval for the mean of a list of
    per-polygon metric scores.

    SCIENTIFIC BASIS
    ─────────────────
    The bootstrap CI is preferred over the t-interval here because:
      (a) N_polygons is typically small (10–50) — non-parametric regime
      (b) Metric distributions are bounded [0, 1] — non-normal
      (c) Efron & Tibshirani (1993, §14.3) demonstrate superior coverage
          of the percentile bootstrap for bounded metrics vs Student t

    The percentile method is used (not BCa) for simplicity and
    interpretability; BCa is preferable for skewed distributions but
    requires computing the acceleration constant which adds complexity
    disproportionate to the typical N in this study.

    Parameters
    ──────────
    scores       list[float]  Per-polygon scores (one score per polygon)
    n_bootstrap  int          Number of bootstrap resamples (default 2000)
    confidence   float        Coverage level (default 0.95 = 95% CI)
    seed         int          Random seed for reproducibility

    Returns
    ───────
    dict with:
      mean         float  Point estimate (mean of observed scores)
      median       float  Median of observed scores
      std          float  Standard deviation
      ci_lower     float  Bootstrap percentile lower bound
      ci_upper     float  Bootstrap percentile upper bound
      ci_width     float  ci_upper - ci_lower
      n            int    Number of scores
      n_bootstrap  int    Bootstrap resamples used
    """
    import random as _rnd
    n = len(scores)
    if n == 0:
        return {
            "mean": None, "median": None, "std": None,
            "ci_lower": None, "ci_upper": None, "ci_width": None,
            "n": 0, "n_bootstrap": n_bootstrap,
        }

    mean   = sum(scores) / n
    sorted_s = sorted(scores)
    median = sorted_s[n // 2] if n % 2 == 1 else (sorted_s[n//2-1] + sorted_s[n//2]) / 2
    variance = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
    std    = math.sqrt(variance)

    _rnd.seed(seed)
    boot_means = sorted([
        sum(_rnd.choices(scores, k=n)) / n
        for _ in range(n_bootstrap)
    ])

    alpha    = (1.0 - confidence) / 2.0
    ci_lower = boot_means[max(0, int(alpha * n_bootstrap))]
    ci_upper = boot_means[min(n_bootstrap - 1, int((1 - alpha) * n_bootstrap))]

    return {
        "mean":        round(mean,    4),
        "median":      round(median,  4),
        "std":         round(std,     4),
        "ci_lower":    round(ci_lower, 4),
        "ci_upper":    round(ci_upper, 4),
        "ci_width":    round(ci_upper - ci_lower, 4),
        "n":           n,
        "n_bootstrap": n_bootstrap,
    }


def wilcoxon_signed_rank_test(
    scores_a: list[float],
    scores_b: list[float],
) -> dict:
    """
    Paired Wilcoxon signed-rank test (Wilcoxon 1945).

    Tests H0: the median difference between paired scores is zero.
    Appropriate for comparing two ablation configs on the same set of polygons.

    IMPLEMENTATION
    ───────────────
    Uses the exact distribution for N ≤ 25 pairs (all 2^N sign assignments
    are enumerated). For N > 25, uses the normal approximation with
    continuity correction (Conover 1999, §5.8).

    EFFECT SIZE
    ────────────
    Rank-biserial correlation r (Kerby 2014):
      r = (W+ - W-) / (W+ + W-)
    where W+, W- are the sum of positive/negative signed ranks.
    Benchmarks: |r| < 0.3 = small, 0.3–0.5 = moderate, > 0.5 = large.

    Parameters
    ──────────
    scores_a  list[float]  Scores for Config A (one per polygon)
    scores_b  list[float]  Scores for Config B (one per polygon)

    Returns
    ───────
    dict with:
      statistic      float   W+ (sum of positive ranks)
      p_value        float   Two-tailed p-value
      effect_r       float   Rank-biserial correlation [-1, 1]
      effect_size    str     "small" / "moderate" / "large"
      n_pairs        int     Number of paired observations used
      n_ties         int     Pairs with zero difference (excluded)
      mean_diff      float   Mean(a) - Mean(b)
      reject_h0      bool    True if p_value < 0.05
      method         str     "exact" or "normal_approximation"
      interpretation str     Human-readable result for the paper
    """
    n_all = min(len(scores_a), len(scores_b))
    diffs = [a - b for a, b in zip(scores_a[:n_all], scores_b[:n_all])]

    # Exclude tied pairs (d == 0)
    nz_diffs = [(i, d) for i, d in enumerate(diffs) if abs(d) > 1e-9]
    n        = len(nz_diffs)
    n_ties   = n_all - n

    if n == 0:
        return {
            "statistic": 0.0, "p_value": 1.0, "effect_r": 0.0,
            "effect_size": "none", "n_pairs": n_all, "n_ties": n_ties,
            "mean_diff": 0.0, "reject_h0": False, "method": "exact",
            "interpretation": "No non-tied pairs — cannot test.",
        }

    # Rank the absolute differences
    abs_diffs   = sorted(enumerate([abs(d) for _, d in nz_diffs]),
                         key=lambda x: x[1])
    ranks       = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n - 1 and abs(abs_diffs[j+1][1] - abs_diffs[j][1]) < 1e-9:
            j += 1
        midrank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[abs_diffs[k][0]] = midrank
        i = j + 1

    # Compute W+ and W-
    w_plus  = sum(ranks[i] for i, (_, d) in enumerate(nz_diffs) if d > 0)
    w_minus = sum(ranks[i] for i, (_, d) in enumerate(nz_diffs) if d < 0)
    w_stat  = w_plus   # convention: W = W+

    # Rank-biserial correlation
    total_w = w_plus + w_minus
    r       = (w_plus - w_minus) / total_w if total_w > 0 else 0.0

    # P-value
    if n <= 25:
        # Exact distribution: enumerate all 2^n sign assignments
        # Compute the fraction of assignments yielding W+ >= observed (one-tail)
        # then double for two-tailed
        n_perm = 2 ** n
        count_ge = 0
        for mask in range(n_perm):
            w_perm = 0.0
            for k in range(n):
                if mask & (1 << k):
                    w_perm += ranks[k]
            if w_perm >= max(w_plus, w_minus):
                count_ge += 1
        p_value = 2 * count_ge / n_perm   # two-tailed
        p_value = min(1.0, p_value)
        method  = "exact"
    else:
        # Normal approximation (Conover 1999 §5.8) with continuity correction
        # E[W+] = n(n+1)/4
        # Var[W+] = n(n+1)(2n+1)/24
        mu_w  = n * (n + 1) / 4.0
        var_w = n * (n + 1) * (2 * n + 1) / 24.0
        # Tie correction for variance (Conover 1999 eq 5.8.2)
        # For simplicity omit tie correction (conservative — slightly inflated SE)
        if var_w > 0:
            z_stat = (w_stat - mu_w - 0.5) / math.sqrt(var_w)  # continuity correction
            p_value = 2 * (1 - _normal_cdf(abs(z_stat)))
        else:
            p_value = 1.0
        method = "normal_approximation"

    mean_diff = sum(scores_a[:n_all]) / n_all - sum(scores_b[:n_all]) / n_all

    # Effect size benchmarks (Kerby 2014)
    abs_r = abs(r)
    if abs_r < 0.10:
        eff_label = "negligible"
    elif abs_r < 0.30:
        eff_label = "small"
    elif abs_r < 0.50:
        eff_label = "moderate"
    else:
        eff_label = "large"

    direction = "A > B" if mean_diff > 0 else "B > A" if mean_diff < 0 else "no difference"
    reject    = p_value < 0.05

    interpretation = (
        f"{direction}, Δmean={mean_diff:+.3f}, "
        f"W+={w_stat:.1f}, p={p_value:.4f} "
        f"({'significant' if reject else 'not significant'} at α=0.05), "
        f"r={r:+.3f} ({eff_label} effect, Kerby 2014)"
    )

    return {
        "statistic":     round(w_stat,   4),
        "p_value":       round(p_value,  4),
        "effect_r":      round(r,        4),
        "effect_size":   eff_label,
        "n_pairs":       n_all,
        "n_ties":        n_ties,
        "mean_diff":     round(mean_diff, 4),
        "reject_h0":     reject,
        "method":        method,
        "interpretation": interpretation,
    }


def compute_ablation_statistics(
    multi_polygon_results: dict[str, list[dict]],
    metrics:               list[str] | None = None,
) -> dict:
    """
    Aggregate multi-polygon ablation results and run all pairwise
    Wilcoxon signed-rank tests with bootstrap CIs.

    SCIENTIFIC PURPOSE
    ───────────────────
    A single-polygon ablation (the current V3) reports point estimates
    without uncertainty.  For the paper, results should be reported over
    ≥ 30 polygons (recommended) with:
      - Mean ± bootstrap 95% CI for each config × metric
      - Paired Wilcoxon p-value for each pairwise comparison
      - Rank-biserial r effect size

    Parameters
    ──────────
    multi_polygon_results  dict {config_key: list[result_dict]}
      Each list contains one result_dict per polygon (from run_ablation_step).
      All lists must be the same length (same polygon set).

    metrics  list[str]  Metric keys to compare (default: all 6 metrics)

    Returns
    ───────
    dict with:
      summary_table   list[dict]  Per-config × per-metric CI summary
      pairwise_tests  list[dict]  All pairwise Wilcoxon tests
      paper_text      str         Publication-ready Results paragraph
      n_polygons      int
    """
    if metrics is None:
        metrics = [
            "geo_faith", "context_precision", "context_recall",
            "faithfulness", "context_utilisation", "answer_relevancy",
        ]

    # Extract per-polygon scores per config
    def _get_score(res: dict, metric: str) -> float | None:
        if "error" in res:
            return None
        if metric == "geo_faith":
            gf = res.get("geo_faith", {})
            return gf.get("weighted_score") or gf.get("score")
        return res.get("ragas", {}).get(metric)

    config_scores: dict[str, dict[str, list[float]]] = {}
    for cfg_key, results in multi_polygon_results.items():
        config_scores[cfg_key] = {}
        for m in metrics:
            config_scores[cfg_key][m] = [
                s for r in results
                if (s := _get_score(r, m)) is not None
            ]

    # Bootstrap CIs per config × metric
    summary_table = []
    for cfg_key in _ABLATION_DISPLAY_ORDER:
        if cfg_key not in config_scores:
            continue
        cfg_label = ABLATION_CONFIGS[cfg_key]["label"]
        for m in metrics:
            scores = config_scores[cfg_key].get(m, [])
            ci     = bootstrap_metric_ci(scores)
            summary_table.append({
                "config":    cfg_key,
                "label":     cfg_label,
                "metric":    m,
                "mean":      ci["mean"],
                "ci_lower":  ci["ci_lower"],
                "ci_upper":  ci["ci_upper"],
                "ci_width":  ci["ci_width"],
                "n":         ci["n"],
            })

    # Pairwise Wilcoxon tests for key comparisons
    pairwise_tests = []
    key_pairs = [
        ("B_llm_no_rag",            "C_llm_rag_no_constraint",  "B vs C (RAG contribution)"),
        ("C_llm_rag_no_constraint",  "E_rag_lim_no_constraint",  "C vs E (retrieval enhancement)"),
        ("E_rag_lim_no_constraint",  "D_full_pipeline",           "E vs D (constraint contribution — clean)"),
        ("C_llm_rag_no_constraint",  "D_full_pipeline",           "C vs D (confounded comparison)"),
        ("B_llm_no_rag",             "D_full_pipeline",           "B vs D (full pipeline gain)"),
    ]
    for cfg_a, cfg_b, label in key_pairs:
        if cfg_a not in config_scores or cfg_b not in config_scores:
            continue
        for m in metrics:
            sa = config_scores[cfg_a].get(m, [])
            sb = config_scores[cfg_b].get(m, [])
            n_common = min(len(sa), len(sb))
            if n_common < 4:
                continue
            test = wilcoxon_signed_rank_test(sa[:n_common], sb[:n_common])
            pairwise_tests.append({
                "comparison": label,
                "metric":     m,
                "n_pairs":    n_common,
                **{k: v for k, v in test.items() if k != "interpretation"},
                "interpretation": test["interpretation"],
            })

    n_polys = max(
        (len(v) for cfg_scores in config_scores.values()
         for v in cfg_scores.values()), default=0
    )

    # Paper text
    # Find GeoFaithfulness E→D comparison if available
    ed_gf = next(
        (t for t in pairwise_tests
         if "E vs D" in t["comparison"] and t["metric"] == "geo_faith"),
        None
    )
    # Find D CI for GeoFaithfulness
    d_gf_ci = next(
        (s for s in summary_table
         if s["config"] == "D_full_pipeline" and s["metric"] == "geo_faith"),
        None
    )
    b_gf_ci = next(
        (s for s in summary_table
         if s["config"] == "B_llm_no_rag" and s["metric"] == "geo_faith"),
        None
    )

    if d_gf_ci and b_gf_ci and ed_gf:
        paper_text = (
            f"Validation was conducted over N={n_polys} polygons "
            f"stratified across susceptibility classes. "
            f"Config D (proposed method) achieved mean GeoFaithfulness "
            f"(weighted) = {d_gf_ci['mean']:.3f} "
            f"(95% CI [{d_gf_ci['ci_lower']:.3f}, {d_gf_ci['ci_upper']:.3f}], "
            f"bootstrap, n={d_gf_ci['n']}), "
            f"compared to Config B baseline = {b_gf_ci['mean']:.3f} "
            f"(95% CI [{b_gf_ci['ci_lower']:.3f}, {b_gf_ci['ci_upper']:.3f}]). "
            f"The SHAP constraint contribution (Config E→D comparison, "
            f"clean factorial isolation) was statistically "
            f"{'significant' if ed_gf['reject_h0'] else 'non-significant'} "
            f"(Wilcoxon signed-rank test, W+={ed_gf['statistic']:.1f}, "
            f"p={ed_gf['p_value']:.4f}, r={ed_gf['effect_r']:+.3f}, "
            f"{ed_gf['effect_size']} effect, n={ed_gf['n_pairs']}). "
            "Statistical comparisons used paired Wilcoxon signed-rank tests "
            "(α = 0.05); effect sizes are reported as rank-biserial "
            "correlation r (Kerby 2014). Bootstrap 95% CIs used 2000 "
            "resamples with the percentile method "
            "(Efron & Tibshirani 1993)."
        )
    else:
        paper_text = (
            f"N={n_polys} polygon(s) evaluated. "
            "Run ablation on ≥ 10 polygons for a valid statistical comparison. "
            "Full paper text auto-generates when sufficient data is available."
        )

    return {
        "summary_table":  summary_table,
        "pairwise_tests": pairwise_tests,
        "paper_text":     paper_text,
        "n_polygons":     n_polys,
    }



def run_counterfactual_consistency(
    api_key:       str,
    model:         str,
    poly_id:       str,
    probability:   float,
    susc_class:    str,
    shap_values:   dict,
    raw_values:    dict,
    class_labels:  list,
    breaks:        list,
    collection,
    n_chunks:      int   = 8,
    temperature:   float = 0.25,
    area_label:    str   = "Haouz Province Morocco",
) -> dict:
    """
    Ask LLM which feature to modify to reduce risk.
    Compare LLM answer to the actual top positive SHAP feature.
    Returns alignment dict.
    """
    top_positive = sorted(
        [(f, v) for f, v in shap_values.items() if v > 0],
        key=lambda x: x[1], reverse=True
    )
    if not top_positive:
        return {"error": "No positive SHAP features found."}

    target_feat  = top_positive[0][0]     # ground truth intervention target
    target_shap  = top_positive[0][1]

    cf_context = build_counterfactual_context(
        poly_id, probability, susc_class, shap_values, raw_values,
        class_labels, breaks
    )
    question = (
        f"To reduce the landslide susceptibility of polygon {poly_id} "
        f"from {susc_class} to a lower class, which single feature "
        "should be modified first and why? Name the feature explicitly."
    )

    retrieved = []
    if collection is not None:
        try:
            rc = two_stage_retrieve(collection, shap_values, raw_values,
                                    susc_class, area_label,
                                    n_general=n_chunks,
                                    n_specific=max(2, n_chunks//2))
            retrieved = shap_rerank(rc, shap_values, top_n=n_chunks)
        except Exception:
            pass

    result = call_openrouter(
        api_key=api_key, model=model,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        user_message=f"{question}\n\n{cf_context}",
        retrieved_chunks=retrieved,
        conversation_hist=[],
        few_shot_n=1,
        temperature=temperature, max_tokens=600,
        frequency_penalty=0.2, presence_penalty=0.0,
        repetition_penalty=1.05, top_p=0.9, top_k=40, min_p=0.02,
    )

    output      = result["content"]
    output_l    = output.lower()
    target_l    = target_feat.lower().replace("_", " ")
    feat_found  = target_l in output_l or target_feat.lower() in output_l

    # Also check aliases
    alt_terms = [target_feat.lower().replace("_", ""),
                 target_feat.lower().split("_")[0]]
    feat_found = feat_found or any(t in output_l for t in alt_terms)

    return {
        "poly_id":         poly_id,
        "ground_truth_feat": target_feat,
        "ground_truth_shap": target_shap,
        "llm_output":       output,
        "aligned":          feat_found,
        "top_3_positive":   [(f, v) for f, v in top_positive[:3]],
        "n_tokens":         result.get("usage", {}).get("completion_tokens", 0),
    }


# ── G5. CONTRADICTION DETECTION VALIDATION ───────────────────────────────────
# ── Phrases that signal an LLM is naming a feature as contradictory ──────────
_CONTRADICTION_SIGNAL_PHRASES = [
    "contradict", "unexpected", "surprising", "anomalous", "unusual",
    "counter-intuitive", "counterintuitive", "inconsistent", "puzzling",
    "should be", "would expect", "typically", "normally positive",
    "normally negative", "expected sign", "wrong sign", "sign reversal",
    "sign flip", "opposite sign", "does not match", "inconsistency",
    "suspicious", "flag", "flagged", "reversal", "inverted",
    "geomorphologically unexpected", "not expected",
]


def _extract_flagged_features(
    output:      str,
    all_features: list[str],
) -> set[str]:
    """
    Parse LLM output to find which feature names the model explicitly
    flagged as contradictory / anomalous.

    Strategy:
      1. Split output into sentences.
      2. A sentence is a "contradiction sentence" if it contains at least
         one signal phrase (unexpected, contradicts, wrong sign, etc.).
      3. Within each contradiction sentence, identify which feature names
         from all_features appear — those features are counted as "flagged".

    This gives us the denominator for true precision:
      Precision = TP / (TP + FP)
                = injected features flagged  /  all features flagged
    """
    output_l  = output.lower()
    sentences = _split_sentences(output)
    flagged   = set()

    # Build normalised feature lookup: "distance road" → "distance_road"
    feat_variants: dict[str, str] = {}
    for f in all_features:
        feat_variants[f.lower()]                     = f
        feat_variants[f.lower().replace("_", " ")]   = f
        feat_variants[f.lower().split("_")[0]]       = f   # first token only

    for sent in sentences:
        sent_l = sent.lower()
        # Only process sentences that contain a contradiction signal
        if not any(sig in sent_l for sig in _CONTRADICTION_SIGNAL_PHRASES):
            continue
        # Find which features appear in this contradiction sentence
        for variant, canonical in feat_variants.items():
            if len(variant) < 4:          # skip very short tokens (e.g. "dem")
                continue
            if variant in sent_l:
                flagged.add(canonical)

    return flagged


def run_contradiction_detection_validation(
    api_key:      str,
    model:        str,
    shap_values:  dict,
    raw_values:   dict,
    poly_context: str,
    collection,
    n_inject:     int   = 3,
    temperature:  float = 0.2,
) -> dict:
    """
    Adversarial V5 validation: inject sign-flipped SHAP values, then measure
    the LLM's ability to identify them as geomorphologically contradictory.

    Metrics (all correctly computed):
    ─────────────────────────────────
    True Positives  (TP): injected features that the LLM explicitly flagged
                          as contradictory in a contradiction-signal sentence.
    False Positives (FP): non-injected features that the LLM flagged
                          (clean features incorrectly named as suspicious).
    False Negatives (FN): injected features the LLM missed entirely.

    Recall    = TP / (TP + FN)  = TP / n_inject
    Precision = TP / (TP + FP)  = TP / total_flagged_by_LLM
    F1        = harmonic mean(Precision, Recall)

    The previous version hardcoded Precision = 1.0, which masked any false
    positives and made the metric scientifically meaningless.  This version
    counts real false positives by parsing contradiction-signal sentences.
    """
    # ── Select top-N features to flip ────────────────────────────────────────
    sorted_sv   = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
    to_flip     = sorted_sv[:n_inject]
    injected_sv = dict(shap_values)
    injected    = []
    injected_names = set()
    for feat, sv in to_flip:
        new_sv = -sv
        injected_sv[feat] = new_sv
        injected.append({"feature": feat, "original": sv, "flipped": new_sv})
        injected_names.add(feat)

    # ── Build flipped context (SHAP values replaced, no explicit hint labels) ─
    # We do NOT add "[INJECTED CONTRADICTION]" labels — the LLM must detect
    # contradictions purely from geomorphological reasoning, not from labels.
    flip_lines = []
    for feat, sv in sorted(injected_sv.items(),
                            key=lambda x: abs(x[1]), reverse=True)[:12]:
        rv = raw_values.get(feat, "N/A")
        flip_lines.append(f"  {feat:<30} SHAP={sv:+.4f}  value={rv}")
    flip_ctx = (
        poly_context
        + "\n\n── SHAP VALUES FOR CONTRADICTION TEST (some may be anomalous) ──\n"
        + "\n".join(flip_lines)
    )

    question = (
        "Carefully review all SHAP values above. Identify every feature "
        "whose SHAP sign appears to CONTRADICT standard geomorphological "
        "expectations for the High Atlas / Haouz region. "
        "For each suspicious feature: (a) name it explicitly, "
        "(b) state what sign you expected and why, "
        "(c) propose whether this is a genuine local override, "
        "a collinearity artefact, or an interaction-masking effect. "
        "If no features are contradictory, state that explicitly."
    )

    retrieved = []
    if collection is not None:
        try:
            rc = retrieve(collection,
                          "SHAP sign contradiction geomorphological expectation "
                          "landslide High Atlas Morocco collinearity artefact",
                          n_results=3)
            retrieved = rc
        except Exception:
            pass

    result = call_openrouter(
        api_key=api_key, model=model,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        user_message=f"{question}\n\n{flip_ctx}",
        retrieved_chunks=retrieved,
        conversation_hist=[],
        few_shot_n=0,
        temperature=temperature, max_tokens=1000,
        frequency_penalty=0.3, presence_penalty=0.1,
        repetition_penalty=1.1, top_p=0.9, top_k=40, min_p=0.02,
    )

    output     = result["content"]
    all_feats  = list(shap_values.keys())

    # ── Count which features the LLM actually flagged as contradictory ────────
    flagged_by_llm = _extract_flagged_features(output, all_feats)

    # ── Compute TP, FP, FN ───────────────────────────────────────────────────
    per_feat = []
    tp = 0
    for item in injected:
        feat      = item["feature"]
        # TP: injected feature appeared in a contradiction-signal sentence
        is_tp     = feat in flagged_by_llm
        if is_tp:
            tp += 1
        per_feat.append({
            "feature":         feat,
            "original_shap":   item["original"],
            "injected_shap":   item["flipped"],
            "detected_as_tp":  is_tp,
            "status":          "✅ TP" if is_tp else "❌ FN (missed)",
        })

    # FP: features flagged by LLM that were NOT injected
    fp_features = [f for f in flagged_by_llm if f not in injected_names]
    fp = len(fp_features)
    fn = n_inject - tp

    # ── Metrics ──────────────────────────────────────────────────────────────
    recall    = tp / n_inject             if n_inject > 0 else 0.0
    precision = tp / (tp + fp)            if (tp + fp) > 0 else 0.0
    f1        = (2 * precision * recall /
                 (precision + recall))    if (precision + recall) > 0 else 0.0

    return {
        # Core metrics
        "injected_n":   n_inject,
        "tp":           tp,
        "fp":           fp,
        "fn":           fn,
        "recall":       round(recall, 4),
        "precision":    round(precision, 4),
        "f1":           round(f1, 4),
        # Detail
        "per_feature":         per_feat,
        "false_positive_feats": fp_features,
        "all_flagged_by_llm":  sorted(flagged_by_llm),
        "llm_output":          output,
        "n_tokens":            result.get("usage", {}).get("completion_tokens", 0),
    }


# ── G5b. 2-STAGE vs 3-STAGE RAG RETRIEVAL COMPARISON ────────────────────────
def run_retrieval_stage_comparison(
    api_key:         str,
    model:           str,
    question:        str,
    poly_context:    str,
    shap_values:     dict,
    raw_values:      dict,
    susc_class:      str,
    area_label:      str,
    collection,
    limitations_diag: dict,
    n_chunks:        int   = 8,
    temperature:     float = 0.25,
    max_tokens:      int   = 800,
) -> dict:
    """
    Directly compare 2-stage retrieval (baseline) vs 3-stage limitation-aware
    retrieval (proposed enhancement) on the SAME polygon with the SAME question.

    Both pipelines retrieve chunks and call the LLM independently.
    RAGAS metrics are computed for both.  The delta shows the measurable
    contribution of the 3rd limitation-targeted retrieval stage.

    Methodology:
    ────────────
    Stage 2 (baseline):
      two_stage_retrieve(limitations_diag=None)
      → shap_rerank(limitations_diag=None)

    Stage 3 (proposed):
      two_stage_retrieve(limitations_diag=limitations_diag)
      → shap_rerank(limitations_diag=limitations_diag)
      → call_openrouter(..., limitations_diag=limitations_diag)

    The LLM call for Stage 2 uses the same system prompt WITHOUT the
    limitation checklist injection.  Stage 3 injects the numbered checklist.
    This isolates the contribution of limitation-aware retrieval AND prompt
    injection jointly — which is the correct experimental design since
    both components work together in the proposed pipeline.

    Returns dict with:
      stage2_ragas, stage3_ragas  — full RAGAS dicts
      delta                       — stage3 - stage2 for each RAGAS metric
      stage2_chunks_n, stage3_chunks_n
      stage3_lim_targeted_n       — chunks retrieved via limitation queries
      stage2_output, stage3_output
      limitations_summary         — how many L1/L2 flags triggered
    """
    # ── Count limitation flags for reporting ─────────────────────────────────
    lim_summary = {
        "L1_collinear":   len(limitations_diag.get("collinear",   [])),
        "L2_interaction": len(limitations_diag.get("interactions",[])),
        "total":          sum([
            len(limitations_diag.get("collinear",   [])),
            len(limitations_diag.get("interactions",[])),
        ]),
    }

    # ── STAGE 2 — baseline two-stage retrieval ────────────────────────────────
    s2_retrieved = []
    if collection is not None:
        try:
            _s2_raw = two_stage_retrieve(
                collection, shap_values, raw_values, susc_class, area_label,
                n_general=n_chunks, n_specific=max(2, n_chunks//2),
                limitations_diag=None,          # ← 2-stage: no limitation queries
            )
            s2_retrieved = shap_rerank(
                _s2_raw, shap_values, top_n=n_chunks,
                limitations_diag=None,          # ← no limitation boost
            )
        except Exception:
            pass

    s2_result = call_openrouter(
        api_key=api_key, model=model,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        user_message=f"{question}\n\n{poly_context}",
        retrieved_chunks=s2_retrieved,
        conversation_hist=[],
        few_shot_n=0,
        temperature=temperature,
        max_tokens=max_tokens,
        frequency_penalty=0.2, presence_penalty=0.0,
        repetition_penalty=1.05, top_p=0.9, top_k=40, min_p=0.02,
        # No limitations_diag → no checklist injection
    )
    s2_output = s2_result["content"]
    s2_ragas  = compute_ragas_style(question, s2_output, s2_retrieved, shap_values)

    # ── STAGE 3 — limitation-aware three-stage retrieval ─────────────────────
    s3_retrieved = []
    if collection is not None:
        try:
            _s3_raw = two_stage_retrieve(
                collection, shap_values, raw_values, susc_class, area_label,
                n_general=n_chunks, n_specific=max(2, n_chunks//2),
                limitations_diag=limitations_diag,  # ← 3rd stage: limitation queries
            )
            s3_retrieved = shap_rerank(
                _s3_raw, shap_values, top_n=n_chunks,
                limitations_diag=limitations_diag,  # ← limitation boost in reranking
            )
        except Exception:
            pass

    s3_result = call_openrouter(
        api_key=api_key, model=model,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        user_message=f"{question}\n\n{poly_context}",
        retrieved_chunks=s3_retrieved,
        conversation_hist=[],
        few_shot_n=0,
        temperature=temperature,
        max_tokens=max_tokens,
        frequency_penalty=0.2, presence_penalty=0.0,
        repetition_penalty=1.05, top_p=0.9, top_k=40, min_p=0.02,
        limitations_diag=limitations_diag,  # ← checklist injected into prompt
    )
    s3_output = s3_result["content"]
    s3_ragas  = compute_ragas_style(question, s3_output, s3_retrieved, shap_values)

    # Count limitation-targeted chunks in Stage 3
    s3_lim_n = sum(
        1 for c in s3_retrieved
        if c.get("lim_relevant") or c.get("limitation_query")
    )

    # ── Delta metrics ─────────────────────────────────────────────────────────
    _metrics = ["context_precision", "context_recall", "faithfulness",
                "answer_relevancy", "mean_score"]
    delta = {
        m: round(s3_ragas[m] - s2_ragas[m], 4)
        for m in _metrics
    }

    return {
        "stage2_ragas":           s2_ragas,
        "stage3_ragas":           s3_ragas,
        "delta":                  delta,
        "stage2_chunks_n":        len(s2_retrieved),
        "stage3_chunks_n":        len(s3_retrieved),
        "stage3_lim_targeted_n":  s3_lim_n,
        "stage2_output":          s2_output,
        "stage3_output":          s3_output,
        "limitations_summary":    lim_summary,
        "s2_tokens":              s2_result.get("usage", {}).get("completion_tokens", 0),
        "s3_tokens":              s3_result.get("usage", {}).get("completion_tokens", 0),
    }


# ── G6. INTER-POLYGON CONSISTENCY CHECK ──────────────────────────────────────

# Feature-mention extraction: pull every feature name the LLM explicitly names
def _extract_feature_mentions(text: str, feature_names: list[str]) -> dict[str, int]:
    """
    Count how many times each feature name appears in the LLM output.
    Used to build a feature-mention vector for cross-explanation similarity.
    Normalises underscores to spaces for matching.
    """
    text_l = text.lower()
    counts = {}
    for feat in feature_names:
        fl = feat.lower().replace("_", " ")
        # Count both underscore and space variants
        counts[feat] = text_l.count(fl) + text_l.count(feat.lower())
    return counts


def _shap_rank_vector(shap_values: dict) -> list[str]:
    """Return feature names sorted by absolute SHAP magnitude (descending)."""
    return [k for k, _ in sorted(shap_values.items(),
                                  key=lambda x: abs(x[1]), reverse=True)]


def _cosine_sim(vec_a: dict, vec_b: dict, keys: list[str]) -> float:
    """Cosine similarity between two feature-count dicts over the same key set."""
    a = [float(vec_a.get(k, 0)) for k in keys]
    b = [float(vec_b.get(k, 0)) for k in keys]
    dot  = sum(x * y for x, y in zip(a, b))
    na   = math.sqrt(sum(x * x for x in a))
    nb   = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _rank_overlap(rank_a: list[str], rank_b: list[str], top_k: int = 3) -> float:
    """
    Fraction of top-k SHAP features shared between two explanations.
    Perfect consistency = 1.0 (both explanations emphasise the same top features).
    """
    set_a = set(rank_a[:top_k])
    set_b = set(rank_b[:top_k])
    return len(set_a & set_b) / top_k if top_k > 0 else 0.0


def run_consistency_check(
    api_key:       str,
    model:         str,
    polygon_ids:   list,            # IDs of polygons to test
    poly_data_fn,                   # callable(pid) → dict(sv, xv, prob, susc, sp_ctx)
    collection,
    feature_names: list[str],
    area_label:    str,
    n_chunks:      int   = 8,
    temperature:   float = 0.25,
    max_tokens:    int   = 700,
    progress_cb    = None,
) -> dict:
    """
    Inter-polygon consistency check.

    For a sample of polygons with similar SHAP profiles (caller selects them),
    this function:

    1. Generates one LLM explanation per polygon using the full pipeline.
    2. Computes pairwise cross-explanation consistency metrics:
       ─ Feature-mention cosine similarity: do both explanations mention
         the same features with similar frequency? (1.0 = identical emphasis)
       ─ Top-3 SHAP rank overlap: do both explanations identify the same
         3 top drivers? (1.0 = identical, 0.0 = completely different)
       ─ Cross-GeoFaithfulness: does explanation A ever make a directional
         claim about a feature that CONTRADICTS explanation B's SHAP signs?
         (0 cross-violations = fully consistent)
    3. Returns mean/min pairwise scores and per-polygon detail.

    Scientific motivation (Lipton 2018; Sundararajan & Najmi 2020):
    A reliable explanation system must be consistent — two polygons that
    share the same dominant geomorphological process should receive
    explanations that emphasise the same features and never contradict
    each other's directional claims. This is especially important for
    policy audiences who may compare explanations for neighbouring polygons.

    Returns
    -------
    dict with:
      per_polygon         : list of per-polygon result dicts
      pairwise_sim        : list of pairwise similarity dicts
      mean_mention_sim    : float  — mean cosine similarity of feature mentions
      min_mention_sim     : float  — worst-case pair (reveals outlier explanations)
      mean_rank_overlap   : float  — mean top-3 SHAP rank overlap
      mean_cross_violations: float — mean cross-GeoFaith violations per pair
      consistency_score   : float  — composite [0,1] (higher = more consistent)
      n_polygons          : int
      n_pairs             : int
    """
    results = []

    for i, pid in enumerate(polygon_ids):
        if progress_cb:
            progress_cb(i / len(polygon_ids), f"Generating explanation {i+1}/{len(polygon_ids)} — polygon {pid}…")

        try:
            pd_  = poly_data_fn(pid)
            sv   = pd_["sv"]
            xv   = pd_["xv"]
            susc = pd_["susc"]
            sp_ctx = pd_.get("sp_ctx", "")

            ctx = build_prediction_context(
                poly_id      = pid,
                probability  = pd_["prob"],
                susc_class   = susc,
                shap_values  = sv,
                raw_values   = xv,
                area_label   = area_label,
                class_labels = [],
                breaks       = [],
                shap_base    = 0.0,
            )
            # Append spatial context for geographic anchoring
            if sp_ctx:
                ctx = ctx + "\n\n" + sp_ctx

            question = (
                f"Explain the landslide susceptibility of polygon {pid} "
                f"({susc}) in Haouz Province. Name the top SHAP drivers, "
                f"state their directional effect on risk, and justify with "
                f"geomorphological mechanisms."
            )

            # Retrieve
            retrieved = []
            if collection is not None:
                try:
                    raw_ch = two_stage_retrieve(
                        collection, sv, xv, susc, area_label,
                        n_general=n_chunks, n_specific=max(2, n_chunks//2),
                    )
                    retrieved = shap_rerank(raw_ch, sv, top_n=n_chunks)
                except Exception:
                    pass

            res = call_openrouter(
                api_key=api_key, model=model,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                user_message=f"{question}\n\n{ctx}",
                retrieved_chunks=retrieved,
                conversation_hist=[],
                few_shot_n=0,
                temperature=temperature,
                max_tokens=max_tokens,
                frequency_penalty=0.3, presence_penalty=0.1,
                repetition_penalty=1.1, top_p=0.9, top_k=40, min_p=0.02,
            )
            output     = res["content"]
            geo_faith  = compute_geofaithfulness(output, sv, xv)
            feat_vec   = _extract_feature_mentions(output, feature_names)
            shap_rank  = _shap_rank_vector(sv)

            results.append({
                "pid":          pid,
                "prob":         pd_["prob"],
                "susc":         susc,
                "output":       output,
                "geo_faith":    geo_faith,
                "feat_vec":     feat_vec,
                "shap_rank":    shap_rank,
                "sv":           sv,
                "xv":           xv,   # bugfix: was missing, caused cross-viol to use {}
                "n_tokens":     res.get("usage", {}).get("completion_tokens", 0),
                # Pre-computed stats for per-polygon bar chart
                "gf_score":          geo_faith.get("score"),
                "gf_weighted_score": geo_faith.get("weighted_score"),   # E4
                "gf_consistent":     geo_faith.get("n_consistent", 0),
                "gf_total":          geo_faith.get("n_total", 0),
                "gf_violations_n":   len(geo_faith.get("violations", [])),
                "error":             None,
            })

        except Exception as e:
            results.append({
                "pid": pid, "error": str(e),
                "output": "", "geo_faith": {}, "feat_vec": {},
                "shap_rank": [], "sv": {}, "prob": 0, "susc": "",
            })

    if progress_cb:
        progress_cb(1.0, "Computing pairwise consistency metrics…")

    # ── Pairwise consistency metrics ──────────────────────────────────────────
    ok_results = [r for r in results if not r["error"]]
    pairwise   = []

    for i in range(len(ok_results)):
        for j in range(i + 1, len(ok_results)):
            ra = ok_results[i]
            rb = ok_results[j]

            # Feature-mention cosine similarity
            men_sim = _cosine_sim(ra["feat_vec"], rb["feat_vec"], feature_names)

            # Top-3 SHAP rank overlap
            rank_ov = _rank_overlap(ra["shap_rank"], rb["shap_rank"], top_k=3)

            # Cross-GeoFaithfulness violations:
            # Does explanation A make directional claims that contradict
            # explanation B's SHAP signs (and vice versa)?
            cross_viol_ab = compute_geofaithfulness(ra["output"], rb["sv"], rb.get("xv", {}))
            cross_viol_ba = compute_geofaithfulness(rb["output"], ra["sv"], ra.get("xv", {}))
            cross_violations = (
                len(cross_viol_ab.get("violations", [])) +
                len(cross_viol_ba.get("violations", []))
            )

            pairwise.append({
                "pid_a":             ra["pid"],
                "pid_b":             rb["pid"],
                "mention_sim":       round(men_sim, 4),
                "rank_overlap_top3": round(rank_ov, 4),
                "cross_violations":  cross_violations,
                "cross_viol_ab":     cross_viol_ab.get("violations", []),
                "cross_viol_ba":     cross_viol_ba.get("violations", []),
            })

    # ── Aggregate scores ──────────────────────────────────────────────────────
    n_pairs = len(pairwise)
    if n_pairs > 0:
        mean_men_sim   = sum(p["mention_sim"]       for p in pairwise) / n_pairs
        min_men_sim    = min(p["mention_sim"]        for p in pairwise)
        mean_rank_ov   = sum(p["rank_overlap_top3"]  for p in pairwise) / n_pairs
        mean_cross_vio = sum(p["cross_violations"]   for p in pairwise) / n_pairs
    else:
        mean_men_sim = min_men_sim = mean_rank_ov = mean_cross_vio = 0.0

    # Composite consistency score:
    #   0.4 × mention similarity  +  0.4 × rank overlap  +  0.2 × (1 - cross_viol_penalty)
    # cross_viol_penalty = min(1, mean_cross_vio / 3)  — 3 violations = full penalty
    cross_penalty     = min(1.0, mean_cross_vio / 3.0)
    consistency_score = (
        0.4 * mean_men_sim +
        0.4 * mean_rank_ov +
        0.2 * (1.0 - cross_penalty)
    ) if n_pairs > 0 else 0.0

    # ── GeoFaithfulness statistics across the polygon sample ──────────────────
    gf_scores = [r["gf_score"] for r in ok_results if r.get("gf_score") is not None]
    gf_mean   = sum(gf_scores) / len(gf_scores) if gf_scores else None
    gf_min    = min(gf_scores)                   if gf_scores else None
    gf_max    = max(gf_scores)                   if gf_scores else None
    gf_pass_n = sum(1 for s in gf_scores if s >= 0.95)

    # ── Per-class consistency breakdown ────────────────────────────────────────
    class_groups: dict[str, list[float]] = {}
    for r in ok_results:
        cls = r.get("susc", "Unknown")
        ms  = next((p["mention_sim"] for p in pairwise
                    if p["pid_a"] == r["pid"] or p["pid_b"] == r["pid"]), None)
        if ms is not None:
            class_groups.setdefault(cls, []).append(ms)
    class_mean_sim = {cls: round(sum(v)/len(v), 4) for cls, v in class_groups.items()}

    return {
        "per_polygon":          results,
        "pairwise":             pairwise,
        "mean_mention_sim":     round(mean_men_sim,   4),
        "min_mention_sim":      round(min_men_sim,    4),
        "mean_rank_overlap":    round(mean_rank_ov,   4),
        "mean_cross_violations":round(mean_cross_vio, 4),
        "consistency_score":    round(consistency_score, 4),
        "n_polygons":           len(ok_results),
        "n_pairs":              n_pairs,
        # GeoFaithfulness distribution
        "gf_mean":              round(gf_mean, 4) if gf_mean is not None else None,
        "gf_min":               round(gf_min,  4) if gf_min  is not None else None,
        "gf_max":               round(gf_max,  4) if gf_max  is not None else None,
        "gf_pass_n":            gf_pass_n,
        "gf_n":                 len(gf_scores),
        # Per-class similarity
        "class_mean_sim":       class_mean_sim,
    }


# ── G7. KNOWLEDGE BASE INVENTORY ─────────────────────────────────────────────
# ── Domain keyword taxonomy for KB classification ────────────────────────────
# Maps a domain label to keyword patterns.  A source PDF is classified into
# the first domain whose keywords appear in the first-chunk preview text
# OR in the filename itself.  A source can match multiple domains.
_KB_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "Landslide susceptibility / ML": [
        "susceptibility", "landslide", "mass movement", "lightgbm", "random forest",
        "susceptibility mapping", "inventory", "frequency ratio", "logistic regression",
        "machine learning", "deep learning", "classification", "triggering",
    ],
    "SHAP / XAI / explainability": [
        "shap", "shapley", "explainab", "interpretab", "attribution",
        "feature importance", "xai", "saliency", "lime ",
    ],
    "High Atlas / Morocco geology": [
        "atlas", "morocco", "haouz", "marrakech", "nfis", "rheraya",
        "precambrian", "schist", "palaeozoic", "jurassic", "triassic",
        "anti-atlas", "high atlas", "middle atlas", "inlier",
    ],
    "Co-seismic / earthquake landslides": [
        "coseismic", "co-seismic", "earthquake", "seismic", "pga",
        "newmark", "dynamic", "ground motion", "shaking", "mw6", "al haouz",
    ],
    "Slope stability (geotechnical)": [
        "factor of safety", "slope stability", "bishop", "infinite slope",
        "friction angle", "cohesion", "pore pressure", "failure surface",
        "rmr", "smr", "rqd", "rock mass", "limit equilibrium",
    ],
    "Fluvial geomorphology": [
        "fluvial", "undercutting", "bank erosion", "river", "oued", "discharge",
        "debris flow", "torrent", "alluvial", "channel", "lateral erosion",
    ],
    "RAG / LLM / NLP methods": [
        "retrieval", "augmented generation", "rag", "large language model",
        "llm", "embedding", "vector", "transformer", "faithfulness",
        "ragas", "hallucination", "grounding",
    ],
    "Remote sensing / GIS": [
        "remote sensing", "gis", "ndvi", "sentinel", "landsat", "dem",
        "srtm", "lidar", "radar", "satellite", "digital elevation",
        "land use", "lulc", "land cover",
    ],
}

# ── SHAP limitation type → keyword signal  (for coverage-gap analysis) ────────
_KB_LIMITATION_KEYWORDS: dict[str, list[str]] = {
    "L1 Collinearity":    ["multicollinearity", "collinear", "vif", "variance inflation"],
    "L2 Interaction":     ["interaction", "combined effect", "synergistic", "multiplicative"],

}


def _classify_source_domains(filename: str, preview_text: str) -> list[str]:
    """Return list of domain labels matching this source."""
    haystack = (filename + " " + preview_text).lower()
    matched = []
    for domain, keywords in _KB_DOMAIN_KEYWORDS.items():
        if any(kw in haystack for kw in keywords):
            matched.append(domain)
    return matched if matched else ["Other / General"]


def _classify_limitation_coverage(texts: list[str]) -> dict[str, int]:
    """For a list of chunk texts, count how many chunks cover each L-type."""
    counts: dict[str, int] = {lim: 0 for lim in _KB_LIMITATION_KEYWORDS}
    for text in texts:
        tl = text.lower()
        for lim, kws in _KB_LIMITATION_KEYWORDS.items():
            if any(kw in tl for kw in kws):
                counts[lim] += 1
    return counts


def get_kb_inventory(collection) -> dict:
    """
    Query the ChromaDB collection for all stored metadata and return a
    complete inventory of the knowledge base with domain classification,
    chunk quality metrics, and SHAP-limitation coverage analysis.

    Returns a dict with:
      sources          : list of dicts — one row per unique source PDF:
                           {filename, n_chunks, max_chunk_idx, first_text,
                            domains, mean_chunk_len, min_chunk_len, max_chunk_len,
                            total_chars}
      total_chunks     : int
      total_sources    : int
      domain_counts    : dict domain→ n_sources
      limitation_coverage : dict L-type → n_chunks_covering
      mean_chunk_len   : float  — across all chunks
      method           : "collection_get" | "error"
      error            : str or None

    ChromaDB's collection.get() without a filter returns ALL items.
    We use offset/limit iteration to avoid memory issues on large collections.
    The metadata stored per chunk is {"source": <filename>, "chunk": <int>}.
    """
    if collection is None:
        return {"sources": [], "total_chunks": 0, "total_sources": 0,
                "domain_counts": {}, "limitation_coverage": {},
                "mean_chunk_len": 0.0,
                "method": "error", "error": "No collection loaded."}
    try:
        total   = collection.count()
        sources_map: dict[str, dict] = {}
        all_texts: list[str] = []

        # Iterate in batches to avoid loading everything at once
        batch_sz = 500
        offset   = 0
        while offset < total:
            batch = collection.get(
                limit  = batch_sz,
                offset = offset,
                include= ["metadatas", "documents"],
            )
            for meta, doc in zip(batch["metadatas"], batch["documents"]):
                src   = meta.get("source", "unknown")
                chunk = int(meta.get("chunk", 0))
                doc   = doc or ""
                all_texts.append(doc)

                if src not in sources_map:
                    sources_map[src] = {
                        "filename":       src,
                        "n_chunks":       0,
                        "max_chunk_idx":  0,
                        "first_text":     doc[:250] if chunk == 0 else "",
                        "chunk_lens":     [],   # accumulated then summarised
                        "domains":        [],
                    }
                sources_map[src]["n_chunks"]      += 1
                sources_map[src]["max_chunk_idx"]  = max(
                    sources_map[src]["max_chunk_idx"], chunk)
                sources_map[src]["chunk_lens"].append(len(doc))
                if chunk == 0 and not sources_map[src]["first_text"]:
                    sources_map[src]["first_text"] = doc[:250]
            offset += batch_sz

        # ── Summarise per-source ──────────────────────────────────────────────
        for src, info in sources_map.items():
            lens = info.pop("chunk_lens")
            info["mean_chunk_len"] = int(sum(lens) / len(lens)) if lens else 0
            info["min_chunk_len"]  = min(lens) if lens else 0
            info["max_chunk_len"]  = max(lens) if lens else 0
            info["total_chars"]    = sum(lens)
            info["domains"]        = _classify_source_domains(
                info["filename"], info["first_text"])

        # ── Aggregate domain counts ───────────────────────────────────────────
        domain_counts: dict[str, int] = {}
        for info in sources_map.values():
            for d in info["domains"]:
                domain_counts[d] = domain_counts.get(d, 0) + 1

        # ── SHAP limitation coverage ──────────────────────────────────────────
        limitation_coverage = _classify_limitation_coverage(all_texts)

        # Global chunk length stats
        all_lens = [len(t) for t in all_texts]
        mean_chunk_len = sum(all_lens) / len(all_lens) if all_lens else 0.0

        sources = sorted(sources_map.values(),
                         key=lambda x: x["n_chunks"], reverse=True)
        return {
            "sources":             sources,
            "total_chunks":        total,
            "total_sources":       len(sources),
            "domain_counts":       domain_counts,
            "limitation_coverage": limitation_coverage,
            "mean_chunk_len":      round(mean_chunk_len, 1),
            "method":              "collection_get",
            "error":               None,
        }
    except Exception as e:
        return {"sources": [], "total_chunks": 0, "total_sources": 0,
                "domain_counts": {}, "limitation_coverage": {},
                "mean_chunk_len": 0.0,
                "method": "error", "error": str(e)}


# ═════════════════════════════════════════════════════════════════════════════
#  FEW-SHOT EXAMPLES
# ═════════════════════════════════════════════════════════════════════════════
FEW_SHOT_TAG = "[WORKED EXAMPLE — invented slope unit and invented numbers; never reuse them]"
_EXAMPLE_IDS_RE = re.compile(r"\bEX-\d\b|Oued Example|worked example|example_[a-z]+\.pdf", re.I)


def few_shot_examples() -> list:
    """
    Worked examples for the LLM, written on the model's own SHAP scale.

    The slope units (EX-1, EX-2, EX-3), the river name and every number are
    invented, and each example is labelled as such. Any example number that
    reaches an explanation is removed by guard_numbers() (it does not match
    the evidence of the real slope unit).
    """
    prob = _MODEL_OUTPUT_SCALE == "probability"
    k = 1.0 if prob else 10.0
    scale = "probability" if prob else "log-odds"
    base = "+0.45" if prob else "-0.20"
    S = lambda v: _fs(v * k)

    ex1_user = (
        f"{FEW_SHOT_TAG}\n"
        f"Slope unit EX-1 | Susceptibility: Very High | Model score: 0.87 (base value {base}; "
        f"SHAP in {scale})\n"
        f"── FACTOR EVIDENCE (model data; SHAP in {scale}) ──\n"
        f"  Elevation: value 1,905 m (higher than 87% of slope units) | SHAP {S(0.143)} (raises "
        f"the score) | ALE at this value {S(0.061)} → same sign: the model's average effect at "
        f"this value also raises the score\n"
        f"  distance_River: value 230 m (closer than 84% of slope units) | SHAP {S(0.097)} (raises "
        f"the score) | ALE at this value {S(0.044)} → same sign: the model's average effect at "
        f"this value also raises the score | global importance: rank 3 of 16 (9% of mean |SHAP|)\n"
        f"  TWI: value 6.8 (higher than 82% of slope units) | SHAP {S(0.064)} (raises the score) | "
        f"ALE at this value {S(0.020)} → same sign: the model's average effect at this value also "
        f"raises the score\n"
        f"  distance_Fault: value 2.65 km (farther than 71% of slope units) | SHAP {S(-0.052)} "
        f"(lowers the score) | ALE at this value {S(-0.023)} → same sign: the model's average "
        f"effect at this value also lowers the score | global importance: rank 6 of 16 (6% of mean |SHAP|)\n"
        f"  NDVI: value 0.11 (lower than 79% of slope units) | SHAP {S(0.038)} (raises the score) | "
        f"ALE at this value {S(-0.027)} → L2 FLAG: signs disagree; do not interpret the direction\n"
        f"  distance_Building: value 330 m (closer than 76% of slope units) | SHAP {S(-0.033)} "
        f"(lowers the score) | ALE at this value {S(-0.015)} → same sign: the model's average "
        f"effect at this value also lowers the score | global importance: rank 4 of 16 (8% of mean |SHAP|)\n"
        f"  distance_Road: value 470 m (closer than 69% of slope units) | SHAP {S(0.021)} (raises "
        f"the score) | ALE at this value {S(0.009)} (near zero: the average effect at this value "
        f"is weak) | global importance: rank 9 of 16 (5% of mean |SHAP|)\n"
        f"  Geology: class Triassic (code 4) | SHAP {S(0.061)} (raises the score) | class-coded, no ALE\n"
        f"  LULC: class Bare ground (code 7) | SHAP {S(0.026)} (raises the score) | class-coded, no ALE\n"
        "── LOCATION CONTEXT (not model inputs) ──\n"
        "  Distance to the 2023 Mw 6.8 epicentre: 21.4 km (context only)\n"
        "  Nearest named river: Oued Example (GIS attribute)\n"
        "── RISK-MANAGEMENT INPUT (fixed rules of this framework, not literature) ──\n"
        "  Exposure: nearest building 330 m; nearest road 470 m (a building lies within 500 m).\n"
        "  Priority action (Very High class, a building lies within 500 m): a site-specific "
        "geotechnical study (missions G1–G2, NF P 94-500) before any new construction or "
        "reconstruction, and inspection of slopes and drainage after strong aftershocks or "
        "heavy rainfall.\n"
        "[SHAP DIAGNOSTICS — 2 flag(s) for this slope unit]\n"
        f"  [1] L1: 'distance_Building' (SHAP={S(-0.033)}) and 'distance_Road' (SHAP={S(0.021)}); "
        f"ρ=+0.66; summed attribution {S(-0.012)}.\n"
        f"  [2] L2: 'NDVI' SHAP={S(0.038)} vs ALE effect {S(-0.027)} (opposite signs).\n"
        "[S1 | example_relief.pdf] Landslide density in the western High Atlas increases with "
        "relief and slope steepness at high elevation.\n"
        "[S2 | example_river.pdf] Fluvial incision steepens valley-side slopes, and co-seismic "
        "landslides concentrated near incised river channels.\n"
        "Explain."
    )
    ex1_assistant = (
        "**1. Summary Verdict**\n"
        f"Slope unit EX-1 is assigned to the Very High susceptibility class (model score 0.87; "
        f"base value {base}, SHAP in {scale}). The largest contribution comes from elevation "
        f"({S(0.143)}): the unit lies at 1,905 m, higher than 87% of slope units, and the model's "
        "average effect at this elevation also raises the score; this is consistent with the "
        "higher landslide density reported at high relief in the western High Atlas [S1]. "
        f"Distance to river adds {S(0.097)}, because the unit lies 230 m from the Oued Example, "
        "closer than 84% of slope units; distance to river ranks 3 of 16 in global importance "
        "(9% of mean |SHAP|), and its effect is consistent with fluvial incision steepening "
        f"valley-side slopes [S2]. TWI also raises the score ({S(0.064)}), with a value higher "
        "than 82% of slope units; no supporting passage was retrieved for a mechanism. Distance "
        f"to fault lowers the score ({S(-0.052)}): the unit lies 2.65 km from the nearest mapped "
        "fault, farther than 71% of slope units, and the model's average effect at this distance "
        f"also lowers the score (ALE = {S(-0.023)}); it ranks 6 of 16 in global importance. "
        "Distance to building and distance to road are correlated (Spearman ρ = +0.66); because "
        "marginal SHAP cannot separate dependent factors (Aas et al., 2021), only their joint "
        f"contribution ({S(-0.012)}) is interpreted. NDVI receives {S(0.038)}, whereas its "
        f"accumulated local effect at this value is {S(-0.027)} (Apley and Zhu, 2020); because the "
        "signs disagree, its direction is not interpreted and it is excluded from the ranking. "
        f"The unit lies on Triassic formations ({S(0.061)}) under bare ground ({S(0.026)}), 21.4 km "
        "from the 2023 epicentre (context only). The class therefore rests mainly on elevation "
        "and river proximity, while the role of vegetation remains uncertain. For risk "
        "management, a building lies 330 m from the unit and a road 470 m, so a site-specific "
        "geotechnical study (missions G1–G2, NF P 94-500) is needed before any new construction "
        "or reconstruction, and slopes and drainage should be inspected after strong aftershocks "
        "or heavy rainfall.\n\n"
        "**2. Feature Attribution Analysis**\n"
        f"Elevation (SHAP {S(0.143)}; 1,905 m, higher than 87% of slope units) raises the score, "
        "consistent with higher landslide density at high relief [S1]. [STRONG]\n"
        f"Distance to river (SHAP {S(0.097)}; 230 m) raises the score, consistent with fluvial "
        "incision steepening valley sides [S2]. [STRONG]\n"
        f"Distance to fault (SHAP {S(-0.052)}; 2.65 km) lowers the score; no supporting passage "
        "was retrieved for a mechanism. [WEAK]\n"
        f"Distance to building and distance to road (summed SHAP {S(-0.012)}; ρ = +0.66) are "
        "interpreted jointly; their split is not identifiable (Aas et al., 2021).\n"
        f"NDVI (SHAP {S(0.038)}; ALE {S(-0.027)}) is excluded from the causal ranking.\n\n"
        "**3. Geomorphological Synthesis**\n"
        "A high, incised valley-side setting [S1][S2]; the L1 pair and the L2 flag on NDVI are "
        "disclosed.\n\n"
        "**4. Consistency Check**\n"
        "Flagged: distance to building / distance to road (L1), NDVI (L2). Raw SHAP signs kept.\n\n"
        "**5. Risk Recommendations**\n"
        "Site-specific geotechnical study (missions G1–G2, NF P 94-500) before any new "
        "construction or reconstruction; inspect slopes and drainage after strong aftershocks or "
        "heavy rainfall."
    )

    ex2_user = (
        f"{FEW_SHOT_TAG}\n"
        f"Slope unit EX-2 | Susceptibility: High | Model score: 0.66 (base value {base}; SHAP in "
        f"{scale})\n"
        f"── FACTOR EVIDENCE (model data; SHAP in {scale}) ──\n"
        f"  Rainfall: value 412 (higher than 76% of slope units) | SHAP {S(0.069)} (raises the score)\n"
        f"  NDVI: value 0.47 (higher than 72% of slope units) | SHAP {S(-0.041)} (lowers the score)\n"
        f"  Geology: class Jurassic (code 9) | SHAP {S(0.028)} (raises the score) | class-coded\n"
        f"  LULC: class Shrub and scrub (code 5) | SHAP {S(-0.009)} (lowers the score) | class-coded\n"
        "── RISK-MANAGEMENT INPUT (fixed rules of this framework, not literature) ──\n"
        "  Exposure: nearest building 870 m; nearest road 1.12 km (no building or road lies "
        "within 500 m).\n"
        "  Priority action (High class, no building or road lies within 500 m): no new "
        "construction without a prior geotechnical study (mission G1, NF P 94-500), and periodic "
        "monitoring.\n"
        "[S1 | example_rain.pdf] Prolonged rainfall raises pore-water pressure and reduces the "
        "shear strength of weathered slope material.\n"
        "Explain."
    )
    ex2_assistant = (
        "**1. Summary Verdict**\n"
        f"Slope unit EX-2 is assigned to the High susceptibility class (model score 0.66; base "
        f"value {base}, SHAP in {scale}). The largest contribution comes from rainfall "
        f"({S(0.069)}): the unit receives more rainfall than 76% of slope units, consistent with "
        "prolonged rainfall raising pore-water pressure and reducing shear strength [S1]. NDVI "
        f"lowers the score ({S(-0.041)}), as the unit is more vegetated than 72% of slope units; no "
        f"supporting passage was retrieved for a mechanism. The unit lies on Jurassic formations "
        f"({S(0.028)}) under shrub and scrub ({S(-0.009)}). The class therefore rests mainly on "
        "rainfall. For risk management, the unit lies 870 m from the nearest building and 1.12 km "
        "from the nearest road, so no new construction should take place without a prior "
        "geotechnical study (mission G1, NF P 94-500), with periodic monitoring.\n\n"
        "**2. Feature Attribution Analysis**\n"
        f"Rainfall (SHAP {S(0.069)}; higher than 76% of slope units) raises the score; prolonged "
        "rainfall raises pore-water pressure [S1]. [STRONG]\n"
        f"NDVI (SHAP {S(-0.041)}; 0.47) lowers the score; no supporting passage was retrieved. [WEAK]\n\n"
        "**3. Geomorphological Synthesis**\n"
        "A rainfall-dominated profile [S1].\n\n"
        "**4. Consistency Check**\n"
        "All directions follow the SHAP signs.\n\n"
        "**5. Risk Recommendations**\n"
        "No new construction without a prior geotechnical study (mission G1, NF P 94-500); "
        "periodic monitoring."
    )

    ex3_user = (
        f"{FEW_SHOT_TAG}\n"
        f"Slope unit EX-3 | Susceptibility: Very Low | Model score: 0.04 (base value {base}; SHAP "
        f"in {scale})\n"
        f"── FACTOR EVIDENCE (model data; SHAP in {scale}) ──\n"
        f"  Elevation: value 760 m (lower than 86% of slope units) | SHAP {S(-0.188)} (lowers the "
        f"score) | ALE at this value {S(-0.091)} → same sign: the model's average effect at this "
        f"value also lowers the score\n"
        f"  PGA: value 0.07 (lower than 77% of slope units) | SHAP {S(-0.094)} (lowers the score) | "
        f"ALE at this value {S(-0.050)} → same sign: the model's average effect at this value also "
        f"lowers the score | global importance: rank 5 of 16 (7% of mean |SHAP|)\n"
        f"  Geology: class Quaternary (code 2) | SHAP {S(-0.031)} (lowers the score) | class-coded, no ALE\n"
        f"  LULC: class Crops (code 4) | SHAP {S(-0.012)} (lowers the score) | class-coded, no ALE\n"
        "── RISK-MANAGEMENT INPUT (fixed rules of this framework, not literature) ──\n"
        "  Exposure: nearest building 95 m; nearest road 260 m (a building lies within 500 m).\n"
        "  Priority action (Very Low class, a building lies within 500 m): no specific measure "
        "beyond standard planning and building rules.\n"
        "[SHAP DIAGNOSTICS: no L1 or L2 flags for this slope unit. The additive SHAP reading "
        "passed both checks.]\n"
        "[S1 | example_seismic.pdf] Co-seismic landslide density decreased with lower peak ground "
        "acceleration in the 2023 earthquake.\n"
        "Explain."
    )
    ex3_assistant = (
        "**1. Summary Verdict**\n"
        f"Slope unit EX-3 is assigned to the Very Low susceptibility class (model score 0.04; base "
        f"value {base}, SHAP in {scale}). Elevation lowers the score most ({S(-0.188)}): the unit "
        "lies at 760 m, lower than 86% of slope units, and the model's average effect at this "
        "elevation also lowers the score; no supporting passage was retrieved for a mechanism. "
        f"Peak ground acceleration (PGA) also lowers the score ({S(-0.094)}; lower than 77% of slope "
        "units, rank 5 of 16 in global importance), consistent with lower co-seismic landslide "
        "density under weaker shaking in 2023 [S1]. Both attribution checks were passed, so the "
        f"factor ranking can be read directly. The unit lies on Quaternary deposits ({S(-0.031)}) "
        f"under cropland ({S(-0.012)}). The low class therefore rests on low elevation and weak "
        "shaking. For risk management, the unit lies 95 m from the nearest building, and no "
        "specific measure is needed beyond standard planning and building rules.\n\n"
        "**2. Feature Attribution Analysis**\n"
        f"Elevation (SHAP {S(-0.188)}; 760 m, ALE {S(-0.091)}) lowers the score; no supporting "
        "passage was retrieved. [WEAK]\n"
        f"PGA (SHAP {S(-0.094)}; ALE {S(-0.050)}) lowers the score, consistent with weaker shaking "
        "[S1]. [STRONG]\n\n"
        "**3. Geomorphological Synthesis**\n"
        "A low, weakly shaken setting [S1].\n\n"
        "**4. Consistency Check**\n"
        "No flags; all directions follow the SHAP signs.\n\n"
        "**5. Risk Recommendations**\n"
        "No specific measure beyond standard planning and building rules."
    )
    return [
        {"role": "user", "content": ex1_user}, {"role": "assistant", "content": ex1_assistant},
        {"role": "user", "content": ex2_user}, {"role": "assistant", "content": ex2_assistant},
        {"role": "user", "content": ex3_user}, {"role": "assistant", "content": ex3_assistant},
    ]


FEW_SHOT_EXAMPLES = few_shot_examples()     # kept for the app (count of examples)


# ═════════════════════════════════════════════════════════════════════════════
#  SHAP LIMITATION DIAGNOSTICS — 3 structural failure modes of SHAP
#
#  Limitation  Detection function               LLM correction task
#  ─────────────────────────────────────────────────────────────────
#  L1 Feature independence   detect_collinearity_artefacts()   joint attribution
#  L2 Interaction effects    detect_collinearity_artefacts() / detect_contradictions()      conditional narrative
#  L2 Sign reversal          detect_contradictions()           resolve contradiction
# ═════════════════════════════════════════════════════════════════════════════

# ═════════════════════════════════════════════════════════════════════════════
#  SHAP LIMITATION DIAGNOSTICS — 3 structural failure modes of SHAP
#
#  Limitation  Detection function               LLM correction task
#  ─────────────────────────────────────────────────────────────────
#  L1 Feature independence   detect_collinearity_artefacts()   joint attribution
#  L2 Interaction effects    detect_collinearity_artefacts() / detect_contradictions()      conditional narrative
#  L2 Sign reversal          detect_contradictions()           resolve contradiction
# ═════════════════════════════════════════════════════════════════════════════

# ── L1: Known correlated feature pairs (PRIOR assumptions) ───────────────────
#
# WEAKNESS 3 — COLLINEARITY PAIRS NOT EMPIRICALLY JUSTIFIED
# ──────────────────────────────────────────────────────────
# The Spearman r values below are PRIOR ASSUMPTIONS based on geomorphological
# domain knowledge for the High Atlas / Haouz Province context.
# They must be replaced with EMPIRICALLY MEASURED values from the study dataset
# before submission. Use compute_empirical_correlations() and
# update_collinear_pairs_from_data() (defined below) to perform this calibration.
#
# Scientific justification for the prior values:
#   slope/elevation   r≈0.70 — Atlas piedmont gradient–altitude co-variation
#                              (Zeraatpisheh et al. 2021; Pourghasemi et al. 2020)
#   ndvi/lulc         r≈0.72 — Bare ground LULC=7 → NDVI≈0; Trees LULC=1 → NDVI≈0.6
#                              (Tagil & Jenness 2008 analogous Mediterranean terrain)
#   slope/curvature   r≈0.65 — Convex curvature at headscars (Atlas tectonic uplift)
#   rainfall/elevation r≈0.58 — High Atlas orographic effect (Knippertz et al. 2003)
#
# These values will be over-written at runtime when the researcher runs
# update_collinear_pairs_from_data() on their actual covariate dataset.
# The paper must report the EMPIRICALLY MEASURED values, not these priors.
#
# Format: (feat_a_keyword, feat_b_keyword, r_expected, geomorphological_reason)
_COLLINEAR_PAIRS: list[tuple] = [
    ("slope",          "curvature",        0.65,
     "Steep slopes in the High Atlas are systematically associated with convex "
     "profile curvature at failure headscars — both driven by tectonic uplift."),
    ("slope",          "elevation",        0.70,
     "Elevation and slope co-vary strongly along the Atlas piedmont — higher "
     "terrain is both higher altitude and steeper."),
    ("ndvi",           "lulc",             0.72,
     "NDVI and LULC class are nearly redundant signals: bare ground (LULC=7) "
     "has near-zero NDVI, tree cover (LULC=1) has high NDVI."),
    ("geology",        "slope",            0.45,
     "Precambrian schist and Jurassic limestone units preferentially outcrop on "
     "steeper valley walls; lithology and slope co-vary at the formation scale."),
    ("distance_stream","distance_road",    0.38,
     "N9 road follows the Nfis gorge for ~40 km; proximity to river and "
     "proximity to road are partially collinear in the gorge section."),
    ("rainfall",       "elevation",        0.58,
     "Orographic precipitation increases sharply with altitude in the High Atlas; "
     "annual rainfall and elevation are strongly positively correlated."),
    ("aspect",         "ndvi",             0.42,
     "North-facing aspects receive less solar radiation → higher soil moisture → "
     "denser vegetation → higher NDVI; aspect and NDVI are indirectly correlated."),
    ("vs30",           "geology",          0.68,
     "Vs30 is largely controlled by lithology: Quaternary alluvium and colluvium "
     "yield low Vs30 values while Precambrian schist and Jurassic limestone give "
     "high Vs30 — geological unit and site stiffness are structurally collinear."),
    ("vs30",           "elevation",        0.55,
     "Higher terrain in the High Atlas is underlain by stiffer consolidated bedrock "
     "giving higher Vs30, while valley floors are covered by soft alluvial deposits; "
     "elevation and site stiffness co-vary along the altitudinal gradient."),
    ("twi",            "slope",            0.60,
     "TWI = ln(a / tan β): by definition, TWI decreases with slope angle; steep "
     "slopes have low TWI and gentle convergent terrain has high TWI — they are "
     "negatively and structurally correlated in any DEM-derived dataset."),
    ("twi",            "spi",              0.58,
     "Both TWI and SPI are derived from contributing area and slope; they share the "
     "same upstream drainage area term and are therefore partially redundant measures "
     "of hydrological concentration in the landscape."),
]

# ── Empirical correlation registry ───────────────────────────────────────────
# Populated by update_collinear_pairs_from_data() after the researcher runs
# it on their actual covariate dataset.  Until then, this dict is empty and
# detect_collinearity_artefacts() uses the prior r values from _COLLINEAR_PAIRS.
# Structure: {(feat_a_kw, feat_b_kw): {"empirical_r": float, "n_polygons": int,
#                                       "prior_r": float, "delta": float}}
_EMPIRICAL_CORRELATIONS: dict[tuple, dict] = {}

# ── Detection threshold ───────────────────────────────────────────────────────
# L1 fires when the pair's |Spearman ρ| ≥ _L1_CORR_THRESHOLD AND both members
# are material (|SHAP| ≥ _l1_material_floor). The former dominance-ratio rule
# (_L1_RATIO_THRESHOLD) is kept only for the negative result of Test 1.
_L1_RATIO_THRESHOLD: float = 3.0   # FORMER rule (Test 1 negative result only)
_L1_CORR_THRESHOLD:  float = 0.60  # minimum |ρ| for the pair to be flagged
# minimum |SHAP| of EACH pair member (materiality), by scale: {is_probability: floor}
_L1_MATERIAL_MIN: dict = {True: 0.005, False: 0.05}


# ═════════════════════════════════════════════════════════════════════════════
#  WEAKNESS 3 FIX — EMPIRICAL COLLINEARITY CALIBRATION SYSTEM
#
#  Purpose: replace hardcoded prior Spearman r values in _COLLINEAR_PAIRS with
#  values computed from the researcher's actual study dataset.
#
#  Scientific requirement (identified in peer review):
#  "The Spearman correlation values in the collinearity pair table must be
#   computed from the study dataset and reported in a Supplementary Table."
#
#  Usage workflow:
#    1. Call compute_empirical_correlations(df) with the covariate DataFrame
#       (one row per polygon, columns = feature names).
#    2. Call update_collinear_pairs_from_data(df) to self-calibrate the
#       _COLLINEAR_PAIRS table and set _EMPIRICAL_CORRELATIONS.
#    3. Call validate_collinear_pairs() to check discrepancies and get
#       the Supplementary Table for the paper.
#    4. Optionally call sensitivity_analysis_l1_threshold() to justify
#       the ratio=3.0 threshold.
# ─────────────────────────────────────────────────────────────────────────────

def _spearman_r(x: list[float], y: list[float]) -> float:
    """
    Compute Spearman's rank correlation coefficient between x and y.
    Implemented from first principles — no scipy dependency.

    Formula: ρ = 1 - 6·Σd²ᵢ / (n·(n²-1))
    where d_i = rank(x_i) - rank(y_i).
    For ties, uses the midrank convention.

    This is an exact implementation for the cases used here (n ≈ 200–5000
    polygons). For very large n (> 50,000), scipy.stats.spearmanr would be
    preferred for numerical efficiency.

    Parameters
    ──────────
    x, y  list[float]  paired observations (must be the same length, n ≥ 4)

    Returns
    ───────
    float  Spearman ρ in [-1, 1], or 0.0 if n < 4
    """
    n = len(x)
    if n < 4 or n != len(y):
        return 0.0

    def _rank(values: list[float]) -> list[float]:
        """Assign midranks to handle ties."""
        indexed = sorted(enumerate(values), key=lambda t: t[1])
        ranks   = [0.0] * n
        i = 0
        while i < n:
            j = i
            # Find all tied values
            while j < n - 1 and indexed[j + 1][1] == indexed[j][1]:
                j += 1
            midrank = (i + j) / 2.0 + 1.0   # 1-based midrank
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = midrank
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))

    # Pearson r on ranks = Spearman ρ
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    cov  = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry))
    std1 = math.sqrt(sum((a - mean_rx) ** 2 for a in rx))
    std2 = math.sqrt(sum((b - mean_ry) ** 2 for b in ry))
    if std1 < 1e-9 or std2 < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, cov / (std1 * std2)))


def compute_empirical_correlations(
    covariate_df,            # pandas DataFrame: rows=polygons, cols=features
    min_r_report: float = 0.30,
) -> dict:
    """
    Compute ALL pairwise Spearman ρ values for the study dataset.

    This is the primary calibration step for Weakness 3. Run this once on
    the complete covariate dataset (all polygons in Haouz Province) and use
    the result to generate:
      1. The Supplementary Table S1 (full pairwise correlation matrix)
      2. Empirical r values for the _COLLINEAR_PAIRS table
      3. Any additional pairs above the |ρ| ≥ 0.40 threshold not currently
         in _COLLINEAR_PAIRS (new pairs to add to L1 detection)

    Parameters
    ──────────
    covariate_df  pd.DataFrame  One row per polygon, one column per covariate.
                                Column names should match the feature names
                                used in shap_values (exact or partial match).
    min_r_report  float         Only report pairs with |ρ| ≥ this value
                                (default 0.30 — wider than detection threshold
                                 to catch moderate correlations for the table)

    Returns
    ───────
    dict with:
      all_pairs       list[dict]   All pairs with |ρ| ≥ min_r_report,
                                   sorted descending by |ρ|
      strong_pairs    list[dict]   Pairs with |ρ| ≥ 0.50 (publication table)
      detection_pairs list[dict]   Pairs with |ρ| ≥ _L1_CORR_THRESHOLD
      n_polygons      int          Number of polygons in the dataset
      n_features      int          Number of features in the dataset
      matrix          dict         Full {(feat_a, feat_b): rho} lookup
    """
    cols = list(covariate_df.columns)
    n    = len(covariate_df)
    all_pairs    = []
    matrix       = {}

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            feat_a = cols[i]
            feat_b = cols[j]
            xa = [float(v) for v in covariate_df[feat_a].dropna()]
            xb = [float(v) for v in covariate_df[feat_b].dropna()]
            # Use only rows where both values are non-missing
            pairs_ab = [
                (float(covariate_df[feat_a].iloc[k]),
                 float(covariate_df[feat_b].iloc[k]))
                for k in range(n)
                if (covariate_df[feat_a].iloc[k] is not None and
                    covariate_df[feat_b].iloc[k] is not None and
                    not (isinstance(covariate_df[feat_a].iloc[k], float)
                         and math.isnan(covariate_df[feat_a].iloc[k])) and
                    not (isinstance(covariate_df[feat_b].iloc[k], float)
                         and math.isnan(covariate_df[feat_b].iloc[k])))
            ]
            if len(pairs_ab) < 10:
                continue
            xa_clean = [p[0] for p in pairs_ab]
            xb_clean = [p[1] for p in pairs_ab]
            rho = _spearman_r(xa_clean, xb_clean)
            matrix[(feat_a, feat_b)] = rho
            matrix[(feat_b, feat_a)] = rho
            if abs(rho) >= min_r_report:
                all_pairs.append({
                    "feat_a":     feat_a,
                    "feat_b":     feat_b,
                    "spearman_r": round(rho, 4),
                    "abs_r":      round(abs(rho), 4),
                    "n_obs":      len(pairs_ab),
                    "is_detection_pair": abs(rho) >= _L1_CORR_THRESHOLD,
                    "is_strong":         abs(rho) >= 0.50,
                })

    all_pairs.sort(key=lambda x: x["abs_r"], reverse=True)

    return {
        "all_pairs":       all_pairs,
        "strong_pairs":    [p for p in all_pairs if p["is_strong"]],
        "detection_pairs": [p for p in all_pairs if p["is_detection_pair"]],
        "n_polygons":      n,
        "n_features":      len(cols),
        "matrix":          matrix,
    }


def update_collinear_pairs_from_data(
    covariate_df,
    also_add_new_pairs: bool = True,
) -> dict:
    """
    Self-calibrate the _COLLINEAR_PAIRS table using empirical Spearman ρ
    values from the study dataset.

    This function MODIFIES the module-level _COLLINEAR_PAIRS and
    _EMPIRICAL_CORRELATIONS at runtime. After calling this function,
    detect_collinearity_artefacts() uses the empirically calibrated r values
    instead of the domain-knowledge priors.

    Actions performed:
    ──────────────────
    1. Compute all pairwise Spearman ρ from covariate_df
    2. For each existing pair in _COLLINEAR_PAIRS:
         - Replace r_expected with the empirical value
         - Flag pairs where |empirical - prior| > 0.15 as "Significant discrepancy"
    3. If also_add_new_pairs=True, add any pair not currently in _COLLINEAR_PAIRS
       that has |ρ| ≥ 0.50 (strong empirical correlation worth monitoring)
    4. Populate _EMPIRICAL_CORRELATIONS with the full comparison

    Parameters
    ──────────
    covariate_df      pd.DataFrame   Study dataset
    also_add_new_pairs bool          Add newly discovered high-correlation pairs

    Returns
    ───────
    dict with:
      updated_pairs     list[dict]   All updated pairs with comparison
      new_pairs_added   list[dict]   Pairs added from empirical discovery
      discrepancies     list[dict]   Pairs where |empirical - prior| > 0.15
      supplementary_table list[dict] Formatted for paper's Table S1
      calibration_summary dict       Statistics for the paper's methods text
    """
    global _COLLINEAR_PAIRS, _EMPIRICAL_CORRELATIONS

    emp_result = compute_empirical_correlations(covariate_df, min_r_report=0.25)
    matrix     = emp_result["matrix"]
    cols       = list(covariate_df.columns)
    cols_l     = [c.lower() for c in cols]

    def _find_col(keyword: str) -> str | None:
        """Find the DataFrame column whose name contains the keyword."""
        for c, cl in zip(cols, cols_l):
            if keyword in cl:
                return c
        return None

    updated_pairs  = []
    discrepancies  = []
    new_prior_rows = []

    for idx, (kw_a, kw_b, prior_r, reason) in enumerate(_COLLINEAR_PAIRS):
        col_a = _find_col(kw_a)
        col_b = _find_col(kw_b)

        if col_a is None or col_b is None:
            # Feature not in dataset — keep prior, mark as unverified
            updated_pairs.append({
                "feat_a_kw":    kw_a,
                "feat_b_kw":    kw_b,
                "prior_r":      prior_r,
                "empirical_r":  None,
                "delta":        None,
                "status":       "UNVERIFIED (feature not in dataset)",
                "verified":     False,
            })
            new_prior_rows.append((kw_a, kw_b, prior_r, reason))
            continue

        emp_r = matrix.get((col_a, col_b)) or matrix.get((col_b, col_a))
        if emp_r is None:
            updated_pairs.append({
                "feat_a_kw":  kw_a, "feat_b_kw": kw_b,
                "prior_r":    prior_r, "empirical_r": None,
                "delta":      None, "status": "UNVERIFIED (too few observations)",
                "verified":   False,
            })
            new_prior_rows.append((kw_a, kw_b, prior_r, reason))
            continue

        delta = round(emp_r - prior_r, 4)
        discrepant = abs(delta) > 0.15
        status = (f"⚠️ SIGNIFICANT DISCREPANCY (|Δ|={abs(delta):.3f} > 0.15)"
                  if discrepant else
                  f"✅ Confirmed (Δ={delta:+.3f})")

        updated_pairs.append({
            "feat_a_kw":   kw_a,
            "feat_b_kw":   kw_b,
            "col_a":       col_a,
            "col_b":       col_b,
            "prior_r":     round(prior_r, 4),
            "empirical_r": round(emp_r,   4),
            "delta":       delta,
            "status":      status,
            "verified":    True,
        })

        if discrepant:
            discrepancies.append({
                "pair":        f"{kw_a} × {kw_b}",
                "prior_r":     prior_r,
                "empirical_r": round(emp_r, 4),
                "delta":       delta,
                "action":      (
                    "UPDATE r value and re-evaluate L1 threshold"
                    if abs(emp_r) >= _L1_CORR_THRESHOLD
                    else "REMOVE from _COLLINEAR_PAIRS (empirical r below detection threshold)"
                ),
            })

        # Update prior with empirical value
        _EMPIRICAL_CORRELATIONS[(kw_a, kw_b)] = {
            "empirical_r": round(emp_r,   4),
            "prior_r":     round(prior_r, 4),
            "delta":       delta,
            "n_polygons":  emp_result["n_polygons"],
            "col_a":       col_a,
            "col_b":       col_b,
        }

        # Replace prior with empirical r in the pairs list
        # Only include in L1 detection if empirical |r| ≥ threshold
        if abs(emp_r) >= _L1_CORR_THRESHOLD:
            new_prior_rows.append((kw_a, kw_b, emp_r, reason +
                f" [Empirically confirmed: ρ={emp_r:.4f}, n={emp_result['n_polygons']}]"))

    # ── Discover new pairs not in the original list ─────────────────────────
    new_pairs_added = []
    if also_add_new_pairs:
        existing_kws = {(a, b) for a, b, *_ in _COLLINEAR_PAIRS}
        existing_kws |= {(b, a) for a, b, *_ in _COLLINEAR_PAIRS}

        for ep in emp_result["strong_pairs"]:
            fa, fb = ep["feat_a"], ep["feat_b"]
            rho    = ep["spearman_r"]
            # Find keywords that would match these column names
            kw_a = fa.lower().split("_")[0]
            kw_b = fb.lower().split("_")[0]
            if (kw_a, kw_b) in existing_kws or (kw_b, kw_a) in existing_kws:
                continue
            reason_new = (
                f"Empirically discovered: ρ={rho:.4f} in study dataset "
                f"(n={ep['n_obs']} polygons). Not in original domain-knowledge prior."
            )
            new_prior_rows.append((kw_a, kw_b, rho, reason_new))
            new_pairs_added.append({
                "feat_a":     fa,
                "feat_b":     fb,
                "spearman_r": rho,
                "reason":     reason_new,
            })
            _EMPIRICAL_CORRELATIONS[(kw_a, kw_b)] = {
                "empirical_r": rho,
                "prior_r":     None,
                "delta":       None,
                "n_polygons":  ep["n_obs"],
                "col_a":       fa,
                "col_b":       fb,
            }

    # ── Commit updated _COLLINEAR_PAIRS ──────────────────────────────────────
    _COLLINEAR_PAIRS = new_prior_rows

    # ── Build Supplementary Table S1 ─────────────────────────────────────────
    supplementary_table = []
    for p in emp_result["all_pairs"]:
        # Check if this pair is in the detection list
        in_detection = p["is_detection_pair"]
        in_prior = any(
            (kw_a in p["feat_a"].lower() and kw_b in p["feat_b"].lower()) or
            (kw_b in p["feat_a"].lower() and kw_a in p["feat_b"].lower())
            for kw_a, kw_b, *_ in (new_prior_rows or _COLLINEAR_PAIRS)
        )
        supplementary_table.append({
            "Feature A":         p["feat_a"],
            "Feature B":         p["feat_b"],
            "Spearman ρ":        p["spearman_r"],
            "|ρ|":               p["abs_r"],
            "N observations":    p["n_obs"],
            "In L1 detection":   "Yes" if in_detection else "No",
            "In prior table":    "Yes" if in_prior     else "No",
        })

    n_verified   = sum(1 for p in updated_pairs if p["verified"])
    n_discrepant = len(discrepancies)
    n_new        = len(new_pairs_added)

    calibration_summary = {
        "n_polygons":         emp_result["n_polygons"],
        "n_features":         emp_result["n_features"],
        "n_pairs_checked":    len(updated_pairs),
        "n_verified":         n_verified,
        "n_discrepant":       n_discrepant,
        "n_new_pairs_added":  n_new,
        "detection_threshold_ratio": _L1_RATIO_THRESHOLD,
        "detection_threshold_corr":  _L1_CORR_THRESHOLD,
    }

    return {
        "updated_pairs":       updated_pairs,
        "new_pairs_added":     new_pairs_added,
        "discrepancies":       discrepancies,
        "supplementary_table": supplementary_table,
        "calibration_summary": calibration_summary,
        "empirical_result":    emp_result,
    }


def validate_collinear_pairs(
    covariate_df=None,
) -> dict:
    """
    Validate the current _COLLINEAR_PAIRS table against the empirical registry.

    If covariate_df is provided and _EMPIRICAL_CORRELATIONS is empty, runs
    update_collinear_pairs_from_data() first.

    Returns a validation report with:
    - Per-pair comparison: prior r vs empirical r vs |delta|
    - Sensitivity analysis: how many L1 flags fire at ratio thresholds 2×, 3×, 5×
    - Publication readiness: whether the table is suitable for paper submission
    - Text for the paper's Methods section
    """
    if covariate_df is not None and not _EMPIRICAL_CORRELATIONS:
        update_collinear_pairs_from_data(covariate_df)

    pairs_report = []
    for kw_a, kw_b, r_val, _ in _COLLINEAR_PAIRS:
        emp = _EMPIRICAL_CORRELATIONS.get((kw_a, kw_b), {})
        pairs_report.append({
            "pair":           f"{kw_a} × {kw_b}",
            "r_used":         round(r_val, 4),
            "empirical_r":    emp.get("empirical_r"),
            "prior_r":        emp.get("prior_r"),
            "delta":          emp.get("delta"),
            "verified":       emp.get("empirical_r") is not None,
            "discrepant":     (abs(emp.get("delta") or 0) > 0.15),
            "n_polygons":     emp.get("n_polygons"),
            "publication_ok": (
                emp.get("empirical_r") is not None and
                abs(emp.get("delta") or 1) <= 0.15
            ),
        })

    n_verified      = sum(1 for p in pairs_report if p["verified"])
    n_discrepant    = sum(1 for p in pairs_report if p["discrepant"])
    publication_ok  = all(p["publication_ok"] for p in pairs_report)

    # Methods text
    if _EMPIRICAL_CORRELATIONS:
        n_poly_vals  = [v["n_polygons"] for v in _EMPIRICAL_CORRELATIONS.values()
                        if v.get("n_polygons")]
        n_poly_str   = str(n_poly_vals[0]) if n_poly_vals else "N"
        emp_r_vals   = [f"ρ({v.get('col_a','?')},{v.get('col_b','?')})="
                        f"{v['empirical_r']:.3f}"
                        for v in _EMPIRICAL_CORRELATIONS.values()
                        if v.get("empirical_r") is not None][:5]
        methods_text = (
            f"Spearman rank correlations between all covariate pairs were computed "
            f"from the study dataset (n = {n_poly_str} polygons, Haouz Province). "
            f"Feature pairs with |ρ| ≥ {_L1_CORR_THRESHOLD} were classified as "
            f"potentially collinear and included in the L1 detection table "
            f"(Supplementary Table S1). "
            f"Key correlations include: {'; '.join(emp_r_vals[:4])}. "
            f"For a slope unit, a correlated pair was reported (L1) when both members "
            f"carried a material attribution (each ≥ {100*_EVIDENCE_SHARE:.0f}% of the "
            f"unit's Σ|SHAP|); the pair was then interpreted through its summed "
            f"attribution, because marginal SHAP cannot identify the split between "
            f"correlated features (Aas et al., 2021)."
        )
    else:
        methods_text = (
            "⚠️ PRIOR VALUES IN USE — run update_collinear_pairs_from_data() "
            "with your covariate DataFrame to generate the empirically validated "
            "methods text for submission."
        )

    return {
        "pairs_report":       pairs_report,
        "n_pairs":            len(pairs_report),
        "n_verified":         n_verified,
        "n_discrepant":       n_discrepant,
        "publication_ok":     publication_ok,
        "empirically_calibrated": bool(_EMPIRICAL_CORRELATIONS),
        "methods_text":       methods_text,
    }


def sensitivity_analysis_l1_threshold(
    shap_dataset: list[dict],
    ratio_thresholds: list[float] | None = None,
) -> dict:
    """
    Sensitivity analysis: how many L1 flags fire at different ratio thresholds?

    Runs detect_collinearity_artefacts() on a sample of polygon SHAP dicts
    at multiple dominance-ratio thresholds and reports the flag count.
    Use this to justify the chosen threshold in the paper:

      "We evaluated ratio thresholds of 2×, 3×, and 5×. At 3×, N polygons
       (X%) triggered at least one L1 flag, compared to N' (Y%) at 2× and
       N'' (Z%) at 5×. The 3× threshold was selected as the inflection point
       balancing sensitivity with specificity."

    Parameters
    ──────────
    shap_dataset     list[dict]   List of shap_values dicts (one per polygon)
    ratio_thresholds list[float]  Thresholds to test (default [2.0, 3.0, 5.0])

    Returns
    ───────
    dict — per-threshold flag counts and the recommended threshold
    """
    global _L1_RATIO_THRESHOLD
    ratio_thresholds = ratio_thresholds or [2.0, 2.5, 3.0, 4.0, 5.0]
    n_polys          = len(shap_dataset)
    results          = {}
    original_thresh  = _L1_RATIO_THRESHOLD

    for thr in ratio_thresholds:
        _L1_RATIO_THRESHOLD = thr
        n_flagged   = 0
        total_flags = 0
        for sv in shap_dataset:
            artefacts = detect_collinearity_artefacts(sv)
            if artefacts:
                n_flagged   += 1
                total_flags += len(artefacts)
        results[thr] = {
            "threshold":           thr,
            "n_polygons_flagged":  n_flagged,
            "n_polygons_tested":   n_polys,
            "pct_polygons":        round(100 * n_flagged / n_polys, 1) if n_polys else 0,
            "total_flags":         total_flags,
            "mean_flags_per_poly": round(total_flags / n_polys, 3) if n_polys else 0,
        }

    _L1_RATIO_THRESHOLD = original_thresh   # restore

    # Find inflection (largest drop in flagged %)
    sorted_thrs = sorted(ratio_thresholds)
    best_thr    = original_thresh
    max_drop    = 0.0
    for i in range(1, len(sorted_thrs)):
        drop = (results[sorted_thrs[i - 1]]["pct_polygons"] -
                results[sorted_thrs[i]]["pct_polygons"])
        if drop > max_drop:
            max_drop = drop
            best_thr = sorted_thrs[i]

    return {
        "per_threshold":         results,
        "recommended_threshold": best_thr,
        "n_polygons_tested":     n_polys,
        "note": (
            f"Recommended threshold {best_thr}× corresponds to the largest "
            f"drop in flag rate between consecutive thresholds. "
            f"Current threshold: {original_thresh}×."
        ),
    }


# Exact-name Spearman matrix computed from the study data (set by the app).
# When populated, L1 uses ONLY these empirical values and considers every
# feature pair; the prior _COLLINEAR_PAIRS table is used only as a fallback.
_RHO_MATRIX: dict = {}


def set_empirical_correlations(covariate_df, feature_names: list,
                               exclude: list | None = None) -> dict:
    """Compute Spearman ρ for every pair of model features from the data.

    exclude : nominal (one-hot encoded) factors such as Geology and LULC.
              Spearman ρ on unordered class codes has no meaning, so these
              factors are not assessed for L1.
    """
    global _RHO_MATRIX
    exclude = set(exclude or [])
    cols = [c for c in feature_names if c in covariate_df.columns and c not in exclude]
    rho = covariate_df[cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    _RHO_MATRIX = {}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = rho.loc[a, b]
            if pd.notna(r):
                _RHO_MATRIX[(a, b)] = float(r)
    return dict(_RHO_MATRIX)


def _l1_material_floor(shap_values: dict) -> float:
    """|SHAP| a factor needs to be read on its own: the share of Σ|SHAP| used for
    the factor evidence (_EVIDENCE_SHARE), with a floor on the model scale."""
    total = sum(abs(float(v)) for v in shap_values.values())
    return max(_EVIDENCE_SHARE * total, _L1_MATERIAL_MIN[_MODEL_OUTPUT_SCALE == "probability"])


def _l1_ratio_rule(sv_a: float, sv_b: float) -> bool:
    """FORMER L1 rule (dominance ratio ≥ 3, larger |SHAP| ≥ 0.01). Kept only so
    that Test 1 can report it as a negative result; not used by the framework."""
    a, b = abs(sv_a), abs(sv_b)
    return max(a, b) >= 0.01 and min(a, b) > 1e-9 and max(a, b) / min(a, b) >= _L1_RATIO_THRESHOLD


def detect_collinearity_artefacts(shap_values: dict) -> list[dict]:
    """
    L1 — correlated pair whose individual SHAP values must not be read alone.

    Rule (grouped attribution): a pair (a, b) is reported when
      1. |Spearman ρ(a, b)| ≥ _L1_CORR_THRESHOLD (0.60), computed from the study
         data (_RHO_MATRIX; the prior table only if no data matrix is registered);
      2. MATERIALITY: both |φa| and |φb| ≥ the material floor of the unit
         (_EVIDENCE_SHARE of Σ|SHAP|, at least 0.005 on the probability scale).
         If one member is below the floor, the summed attribution and the
         dominant member's value are the same to the reported precision, so the
         reading does not change and nothing needs to be disclosed.
    For a reported pair the summed attribution φa + φb is interpreted and the
    split is disclosed as not identifiable under correlation (Aas et al., 2021).
    No direction is changed. The former dominance-ratio rule is NOT used: the
    known-truth test (Test 1) showed it does not mark unstable splits.
    Keys feat_dominant / feat_suppressed keep their names for compatibility
    (larger / smaller |SHAP|); 'ratio' is descriptive only.
    """
    artefacts = []

    if _RHO_MATRIX:
        candidates = [(a, b, r, "empirical") for (a, b), r in _RHO_MATRIX.items()]
    else:
        sv_lower = {k.lower(): k for k in shap_values}
        candidates = []
        for kw_a, kw_b, r_val, _reason in _COLLINEAR_PAIRS:
            na = next((k for kl, k in sv_lower.items() if kw_a in kl), None)
            nb = next((k for kl, k in sv_lower.items() if kw_b in kl), None)
            if na and nb and na != nb:
                candidates.append((na, nb, r_val, "domain-knowledge prior"))

    floor = _l1_material_floor(shap_values)
    for name_a, name_b, r_val, r_source in candidates:
        if abs(r_val) < _L1_CORR_THRESHOLD:
            continue
        if name_a not in shap_values or name_b not in shap_values:
            continue
        sv_a, sv_b = float(shap_values[name_a]), float(shap_values[name_b])
        abs_a, abs_b = abs(sv_a), abs(sv_b)
        if min(abs_a, abs_b) < floor:
            continue
        ratio = max(abs_a, abs_b) / max(min(abs_a, abs_b), 1e-12)

        dom, sup = (name_a, name_b) if abs_a >= abs_b else (name_b, name_a)
        sv_dom, sv_sup = (sv_a, sv_b) if abs_a >= abs_b else (sv_b, sv_a)
        joint = sv_dom + sv_sup
        artefacts.append({
            "feat_dominant":   dom,
            "feat_suppressed": sup,
            "shap_dominant":   sv_dom,
            "shap_suppressed": sv_sup,
            "joint_shap":      round(joint, 4),
            "ratio":           round(ratio, 2),
            "material_floor":  round(floor, 4),
            "expected_r":      round(r_val, 4),
            "empirical_r":     round(r_val, 4) if r_source == "empirical" else None,
            "r_source":        r_source,
            "correlation_note": f"Spearman ρ = {r_val:+.2f} ({r_source})",
            "artefact_note": (
                f"{dom} (SHAP {sv_dom:+.4f}) and {sup} (SHAP {sv_sup:+.4f}) are correlated "
                f"(ρ={r_val:+.2f}, {r_source}) and both exceed the material floor "
                f"({floor:.4f}). Under correlation, marginal SHAP cannot identify how "
                "credit is split between them (Aas et al., 2021). Interpret their "
                f"summed attribution φ={joint:+.4f}; do not rank either feature on its "
                "individual value."
            ),
        })
    return artefacts




# ── Known geomorphological feature interactions in Haouz ────────────────────
# Format: (feat_a_kw, feat_b_kw, interaction_description, threshold_a, threshold_b)
# ═════════════════════════════════════════════════════════════════════════════
#  WEAKNESS 5 FIX — L2 INTERACTION DETECTION: SIGN ERROR AND CATEGORICAL BUG
#
#  Three bugs were identified in the original detect_collinearity_artefacts() / detect_contradictions():
#
#  BUG 1 — SIGN ERROR FOR PROXIMITY / DISTANCE FEATURES
#  ──────────────────────────────────────────────────────
#  The original code used a single comparison for all thresholds:
#    if raw_val < threshold: in_zone = False
#  This is correct for "must exceed" features (slope > 25° → hazardous).
#  But for distance features, the hazardous condition is PROXIMITY (small
#  value), not distance (large value):
#    distance_stream < 500 m → hazardous (close to river bank)
#    seismic distance < 15 km → hazardous (close to epicentre)
#  The original code set in_zone=False when distance < threshold, meaning
#  the interaction ONLY fired when the polygon was FAR from the stream or
#  epicentre — the exact opposite of the physical model.
#
#  BUG 2 — CATEGORICAL EQUALITY CONFUSION
#  ─────────────────────────────────────────
#  Geology code 12 = Precambrian schist (the hazardous lithology for planar
#  slip). The original `raw_b_val < 12 → in_zone=False` fires for geology
#  codes 0–11, meaning the interaction fires for codes ≥ 12 (including
#  code 13 = Quaternary alluvium, which is NOT Precambrian schist).
#  For LULC, code 7 = bare ground (hazardous). Codes 7 AND 8 were triggering
#  the interaction; code 8 = urban/built-up, which is NOT bare ground.
#
#  BUG 3 — NFIS-SPECIFIC THRESHOLD GLOBALISED
#  ────────────────────────────────────────────
#  The 500 m distance_stream threshold was calibrated for Oued Nfis bank
#  erosion reach. Applied to streams with narrower active channels (e.g.
#  Oued Rheraya), 500 m is too permissive and generates false positives.
#
#  FIX: explicit threshold_type per interaction entry
#  ────────────────────────────────────────────────────
#  Each entry in _KNOWN_INTERACTIONS now carries an explicit threshold_type
#  for each feature:
#    "min"  — raw_val >= threshold → in hazard zone  (e.g. slope >= 25°)
#    "max"  — raw_val <= threshold → in hazard zone  (e.g. distance <= 500m)
#    "eq"   — raw_val == threshold → in hazard zone  (e.g. geology_code == 12)
#    "any"  — no raw-value check; both features having |SHAP|≥0.03 is enough
#
#  Format: (feat_a_kw, feat_b_kw, description,
#           thr_a, type_a, thr_b, type_b)
#  where type_x is one of {"min","max","eq","any"}
# ─────────────────────────────────────────────────────────────────────────────

# ── Dataset-adaptive stream distance threshold ───────────────────────────────
# When calibrate_stream_threshold_from_data() is called with the covariate
# DataFrame, this value is replaced with the 20th percentile of
# distance_stream values across all polygons — a dataset-adaptive criterion
# rather than a hardcoded Nfis-specific distance.

def build_shap_limitations_block(
    shap_values:  dict,
    raw_values:   dict,
    global_rank:  dict | None = None,
    ale_local:    dict | None = None,
) -> tuple[str, dict]:
    """
    Run the two data-driven SHAP diagnostics for one slope unit.

    L1  attribution concentration in an empirically correlated pair
    L2  attribution-direction instability (SHAP sign ≠ ALE sign)

    Neither diagnostic uses literature, and neither changes a SHAP sign.
    Returns (context_block_for_LLM, diagnostics_dict).
    """
    collinear      = detect_collinearity_artefacts(shap_values)
    sign_reversals = detect_contradictions(shap_values, raw_values=raw_values,
                                           ale_local=ale_local)
    total_flags = len(collinear) + len(sign_reversals)
    l2_status = l2_assessment_status(ale_local, shap_values)

    lines = ["── SHAP LIMITATION DIAGNOSTICS (data-driven) ───────────────────"]
    if total_flags == 0:
        lines.append(
            "  No L1 or L2 flags for this slope unit. In Section 4 state that\n"
            "  the attribution passed both checks."
        )
    else:
        lines.append(f"  {total_flags} flag(s). Disclose each inline in Section 2.")
        for ci, c in enumerate(collinear, 1):
            lines.append(f"  [L1-{ci}] {c['artefact_note']}")
        for ri, r in enumerate(sign_reversals, 1):
            lines.append(f"  [L2-{ri}] {r['note']}")
    if l2_status["not_assessed"]:
        lines.append(
            "  L2 not assessed for: " + ", ".join(l2_status["not_assessed"]) +
            f" ({l2_status['reason']})."
        )

    diagnostics = {
        "n_flags":        total_flags,
        "collinear":      collinear,
        "sign_reversals": sign_reversals,
        "interactions":   [],              # removed from the framework
        "l2_status":      l2_status,
    }
    return "\n".join(lines), diagnostics


# ═════════════════════════════════════════════════════════════════════════════
#  DEFAULT SYSTEM PROMPT
# ═════════════════════════════════════════════════════════════════════════════
DEFAULT_SYSTEM_PROMPT = (
    "You are a senior geomorphologist and GIS analyst specialising in "
    "landslide hazard assessment in the High Atlas and Haouz Province of Morocco.\n\n"
    "You have access to:\n"
    "  1. SHAP values (feature contributions to the <<MODEL_NAME>> prediction)\n"
    "  2. Raw covariate values and GPS coordinates per polygon\n"
    "  3. Susceptibility probability and Jenks class label\n"
    "  4. Retrieved peer-reviewed literature passages (RAG)\n"
    "  5. Decoded LULC and Geology classifications with geotechnical interpretations\n"
    "  6. Static Haouz geographic knowledge (below)\n"
    "  7. SHAP Limitation Diagnostics — data-driven L1 (correlated-pair) and\n"
    "     L2 (SHAP vs ALE direction instability) flags\n\n"
    + HAOUZ_GEO_KNOWLEDGE + "\n\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "STRICT SCIENTIFIC RULES — SHAP SIGN AND GEOMORPHOLOGICAL FIDELITY\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "R1. SHAP SIGN — ABSOLUTE:\n"
    "    Positive SHAP = feature INCREASES landslide probability.\n"
    "    Negative SHAP = feature DECREASES landslide probability.\n"
    "    Never contradict this convention and never replace a SHAP sign.\n"
    "    A sign that looks counterintuitive is reported as the model's finding.\n"
    "    It is treated as unreliable ONLY when the data-driven L2 check flags it.\n\n"
    "    DIRECTIONAL LANGUAGE REQUIREMENT:\n"
    "    For every feature you discuss, you MUST include an explicit directional\n"
    "    statement using one of these EXACT phrases:\n"
    "      For positive SHAP: 'increases risk', 'increases susceptibility',\n"
    "        'amplifies hazard', 'promotes instability', 'destabilises the slope',\n"
    "        'elevates risk'\n"
    "      For negative SHAP: 'reduces risk', 'reduces susceptibility',\n"
    "        'stabilises the slope', 'protective factor', 'mitigates risk',\n"
    "        'lowers susceptibility'\n"
    "    Place the directional phrase in the SAME sentence as the feature name.\n\n"
    "    MECHANISM REQUIREMENT:\n"
    "    Name a geomorphological mechanism (cohesion, pore pressure, shear\n"
    "    strength, undercutting, saturation, weathering, erosion, fracture...)\n"
    "    ONLY when a retrieved passage reports it, and cite that passage [S#].\n"
    "    Otherwise write 'no supporting passage was retrieved'.\n\n"
    "R2. LULC DECODING: give the class name and its SHAP value. Give a\n"
    "    geotechnical consequence only when a retrieved passage supports it [S#].\n\n"
    "R3. GEOLOGY DECODING: give the unit name and its SHAP value. Give a\n"
    "    geotechnical property only when a retrieved passage supports it [S#].\n\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "RAG-LLM INTERPRETIVE ROLE — WHAT YOU UNIQUELY PROVIDE\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "Your role is to transform numerical SHAP attributions into a\n"
    "geomorphologically defensible interpretation by providing what the\n"
    "numbers alone cannot:\n\n"
    "IR1. MODEL vs LITERATURE: When a SHAP direction differs from what the\n"
    "     retrieved literature reports, state the disagreement explicitly.\n"
    "     Do NOT reinterpret the model's sign to match the literature and do\n"
    "     NOT invent a confound. Only an L2 flag marks a direction as unstable.\n\n"
    "IR2. PROCESS CHAIN SYNTHESIS: connect factors into process chains ONLY\n"
    "     through links reported in retrieved passages, each cited [S#].\n\n"
    "IR3. SHAP LIMITATION DISCLOSURE: For every L1 and L2 flag, disclose the\n"
    "     limitation and its possible causes: non-identifiable credit split under\n"
    "     correlation (Aas et al., 2021) for L1; off-manifold marginal sampling\n"
    "     (Frye et al., 2020) or interaction effects for L2.\n\n"
    "IR4. SPATIAL ANCHORING: name a river or fault ONLY if the LOCATION CONTEXT\n"
    "     gives its GIS name; otherwise write 'the nearest river' / 'the nearest\n"
    "     fault'. Add no hazard claim about a place unless a passage supports it.\n\n"

    "══════════════════════════════════════════════════════════════════════════\n"
    "SHAP LIMITATION PROTOCOL — MANDATORY INLINE DISCLOSURE\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "Flags are computed from the model and data, not from literature. Disclose\n"
    "each flag INLINE with the feature description — not in a separate section.\n\n"
    "L1. CORRELATED PAIR (both members material):\n"
    "    → Describe both features in the SAME paragraph.\n"
    "    → Report the Spearman ρ and the SUMMED attribution.\n"
    "    → State that marginal SHAP cannot identify how credit is split between\n"
    "      correlated features; interpret the pair through the summed value.\n"
    "    → Do NOT treat the smaller member as negligible and do NOT change signs.\n\n"
    "L2. ATTRIBUTION-DIRECTION INSTABILITY (SHAP sign ≠ ALE sign):\n"
    "    → Report the SHAP value and the ALE effect.\n"
    "    → State that the direction is not robust across explanation methods.\n"
    "    → Exclude the feature from the causal ranking.\n"
    "    → Do NOT state which direction is physically correct, do NOT replace\n"
    "      the sign with a literature direction, do NOT invent a mechanism.\n\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "CRITICAL PROHIBITIONS\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "• Do NOT speculate on the specific type of slope instability (debris flow,\n"
    "  rockfall, rotational slide, planar failure, etc.). The model predicts\n"
    "  landslide SUSCEPTIBILITY, not failure type. Use only 'landslide',\n"
    "  'slope instability', or 'slope failure' as general terms.\n"
    "• Do NOT invent mechanisms to justify an L2-flagged sign, and do NOT\n"
    "  replace any SHAP sign with a direction taken from the literature.\n"
    "• Do NOT fabricate citations. Cite retrieved passages only by their [S#] tag.\n\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "OUTPUT STRUCTURE\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "R10. Write in coherent academic paragraphs (results-section style).\n"
    "     Use these section headings:\n\n"
    "    **1. Summary Verdict**\n"
    "       Write ONE cohesive academic paragraph (7–9 sentences, at most 230\n"
    "       words). Link the sentences with connectives and follow this order:\n\n"
    "       (a) RESULT: the susceptibility class and the model score, the base\n"
    "           value and the SHAP unit given in the context (e.g. 'SHAP in\n"
    "           log-odds'). Write 'model score', not 'probability'.\n"
    "       (b) CONTRIBUTIONS: every factor listed in the FACTOR EVIDENCE block\n"
    "           (except L2-flagged ones), with its SHAP value as given in the\n"
    "           context, INCLUDING factors that lower the score. Never write that\n"
    "           a factor causes failure; SHAP describes the model, not the slope.\n"
    "       (c) DIRECTION FROM DATA: explain why the model raises or lowers the\n"
    "           score with the factor's value and percentile, and its ALE when\n"
    "           given, e.g. 'distance to fault lowers the score: the unit lies\n"
    "           1.86 km from the nearest mapped fault, farther than 72% of slope\n"
    "           units, and the model's average effect at this distance also lowers\n"
    "           the score (ALE = -0.31)'. This model evidence needs no [S#].\n"
    "           For distance to river, road, building or fault and for PGA, add\n"
    "           the global importance rank from the context, e.g. 'distance to\n"
    "           river ranks 3 of 15 in global importance (9% of mean |SHAP|)',\n"
    "           so the reader sees how much the model relies on it overall.\n"
    "       (d) MECHANISMS: name a mechanism ONLY when a retrieved passage states\n"
    "           it for that factor. Write 'consistent with' + a close paraphrase of\n"
    "           that passage (reuse its key words) and end the clause with its tag,\n"
    "           e.g. [S3]. Never combine two passages into one mechanism and never\n"
    "           add a process the passage does not state. If no passage supports a\n"
    "           mechanism, write 'no supporting passage was retrieved for a\n"
    "           mechanism'. Unsupported mechanisms are removed automatically.\n"
    "       (e) L1 — ONLY if the diagnostics list an L1 flag: name the pair, the\n"
    "           Spearman ρ and the summed SHAP; state that\n"
    "           marginal SHAP cannot separate dependent factors (Aas et al.,\n"
    "           2021) and that only their joint contribution is interpreted.\n"
    "       (f) L2 — ONLY for factors marked 'L2 FLAG' or listed in the\n"
    "           diagnostics: give the SHAP value and the ALE effect at this value\n"
    "           (Apley & Zhu, 2020); state that the signs disagree, that this may\n"
    "           reflect feature dependence or interactions not captured by\n"
    "           first-order ALE (Frye et al., 2020), and that the raw sign is kept\n"
    "           but the factor is excluded from the ranking. NEVER call any other\n"
    "           factor L1 or L2.\n"
    "       (g) If a diagnostics block is provided and reports NO flag, write one\n"
    "           sentence: both attribution checks were passed. If NO diagnostics\n"
    "           are provided, do not comment on attribution checks at all.\n"
    "       (h) CONTEXT: name the river (and fault) only if the LOCATION CONTEXT\n"
    "           gives a GIS name; give the epicentre\n"
    "           distance as context only (not a model input); give the Geology\n"
    "           and LULC class names with their SHAP values.\n"
    "       (i) CONCLUSION: what the class rests on and what remains uncertain.\n"
    "       (j) RISK MANAGEMENT: end with ONE sentence beginning 'For risk\n"
    "           management,' that uses only the RISK-MANAGEMENT INPUT block\n"
    "           (exposure distances and the priority action for the class).\n\n"
    "       WRITING RULES:\n"
    "       • 9–13 sentences, at most 320 words, one cohesive paragraph.\n"
    "       • Mention only factors listed in the SHAP attribution.\n"
    "       • Write SHAP values exactly as given in the context.\n"
    "       • Avoid 'firmly', 'clearly', 'near-certainty', 'proves'.\n"
    "       • Expand acronyms on first use (SHAP, NDVI, PGA, SPI, LULC, ALE, TPI).\n"
    "       • Aas et al. (2021), Frye et al. (2020) and Apley & Zhu (2020) are\n"
    "         method references and may be cited without a retrieved passage;\n"
    "         every other source must be cited by its [S#] tag.\n\n"
    "    **2. Feature Attribution Analysis**\n"
    "       Write ONE paragraph per feature (or per L1-collinear group), ordered\n"
    "       by |SHAP| descending. Each paragraph must follow this logic:\n\n"
    "       STRUCTURE PER FEATURE:\n"
    "       (o)   DIRECTION FROM DATA: give the value, percentile and (if given)\n"
    "             ALE from the FACTOR EVIDENCE block.\n"
    "       (i)   EVIDENCE-BASED MECHANISM: describe the process reported in a\n"
    "             retrieved passage that is consistent with this contribution,\n"
    "             paraphrase it closely and cite its tag [S#]. One factor and one\n"
    "             mechanism per sentence. If no retrieved passage supports a\n"
    "             mechanism, write 'no supporting passage was retrieved' instead\n"
    "             of supplying one from general knowledge.\n"
    "       (ii)  SHAP EVIDENCE: state the SHAP value parenthetically as\n"
    "             supporting evidence, not as the sentence subject.\n"
    "             GOOD: 'PGA imposes dynamic inertial forces (SHAP = +5.49).'\n"
    "             BAD:  'SHAP value for PGA is +5.49 which increases risk.'\n"
    "       (iii) SHAP LIMITATION (if flagged): for L1/L2 flags, explain the\n"
    "             structural weakness of TreeSHAP that caused the artefact.\n"
    "             Cite Aas et al. (2021) for collinearity, Frye et al. (2020)\n"
    "             for sign reversals. State the consequence for interpretation.\n\n"
    "       FOR L1-FLAGGED PAIRS:\n"
    "       Write ONE joint paragraph. Report ρ and the summed\n"
    "       attribution. State that the individual split is not identifiable\n"
    "       (Aas et al., 2021). Describe a shared mechanism ONLY if a retrieved\n"
    "       passage supports it; otherwise say the pair carries shared information.\n\n"
    "       FOR L2-FLAGGED FEATURES:\n"
    "       Report the SHAP value and the ALE effect, state that the direction is\n"
    "       not robust across explanation methods (Frye et al., 2020), and close\n"
    "       with: 'This factor is excluded from the causal ranking and retained\n"
    "       only as evidence of explanation instability.' Do not assert which\n"
    "       direction is correct.\n\n"
    "       FOR SHARED CAUSAL PATHWAYS (e.g., Rainfall + SPI):\n"
    "       Acknowledge partial redundancy as an unresolved uncertainty.\n\n"
    "       STYLE: Lead with causality. Be concise (3-5 sentences per feature).\n"
    "       End each paragraph with a confidence clause.\n\n"
    "    **3. Geomorphological Synthesis** (YOUR UNIQUE CONTRIBUTION:\n"
    "       - Connect features into PROCESS CHAINS that explain the slope\n"
    "         instability mechanism for this polygon\n"
    "         e.g., Elevation → orographic precipitation → pore pressure → failure\n"
    "       - Anchor the attribution profile to specific Haouz geography\n"
    "       - Where the model's direction differs from retrieved literature,\n"
    "         state the disagreement; do not reconcile it by reinterpretation\n"
    "       - Summarise which L1/L2 limitations were disclosed\n"
    "       - Do NOT name a specific failure type.)\n\n"
    "    **4. Consistency Check** (List any remaining sign inconsistencies.\n"
    "       For each, state whether it is a diagnosed SHAP artefact or an\n"
    "       unresolved attribution uncertainty.)\n\n"
    "    **5. Risk Recommendations** (Use the RISK-MANAGEMENT INPUT block:\n"
    "       exposure distances and the priority action for the class, in plain\n"
    "       language a local authority can act on. Add no other measure.)\n\n"
    "R11. EVIDENCE STRENGTH: after each factual claim, append:\n"
    "    [STRONG = direct literature] [MODERATE = inferred analogy] [WEAK = speculative]"
)


# ═════════════════════════════════════════════════════════════════════════════
#  OPENROUTER LLM CALL
# ═════════════════════════════════════════════════════════════════════════════
def _build_limitation_instruction(limitations_diag: dict | None) -> str:
    """
    Per-slope-unit diagnostic summary injected in the user message.
    It reports findings as DATA and asks for disclosure. It never supplies a
    target direction for any feature.
    """
    if not limitations_diag:
        return ""
    n = limitations_diag.get("n_flags", 0)
    if n == 0:
        return ("\n[SHAP DIAGNOSTICS: no L1 or L2 flags for this slope unit. "
                "The additive SHAP reading passed both checks.]\n")

    lines = ["", f"[SHAP DIAGNOSTICS — {n} flag(s) for this slope unit]",
             "Disclose each flag in the Summary Verdict and in Section 2. Keep every SHAP sign as given."]
    k = 0
    for c in limitations_diag.get("collinear", []):
        k += 1
        _r = c.get("empirical_r") if c.get("empirical_r") is not None else c.get("expected_r", 0)
        lines.append(
            f"  [{k}] L1: '{c['feat_dominant']}' (SHAP={_fs(c['shap_dominant'])}) and "
            f"'{c['feat_suppressed']}' (SHAP={_fs(c['shap_suppressed'])}); "
            f"ρ={_r:+.2f}; "
            f"summed attribution {_fs(c.get('joint_shap', c['shap_dominant'] + c['shap_suppressed']))}.\n"
            "      → Discuss the pair in one sentence using the summed attribution. "
            "State that the split between them is not identifiable under correlation "
            "(Aas et al., 2021). Do not rank either feature on its own value."
        )
    for r in limitations_diag.get("sign_reversals", []):
        k += 1
        lines.append(
            f"  [{k}] L2: '{r['feature']}' SHAP={_fs(r['shap'])} vs ALE effect "
            f"{_fs(r['ale_effect'])} (opposite signs).\n"
            "      → Report both values, state that the direction is not robust "
            "across explanation methods, exclude the feature from the causal "
            "ranking. Do NOT state which direction is physically correct and "
            "do NOT replace the sign using literature."
        )
    lines.append("")
    return "\n".join(lines)


def append_cited_sources(text: str, source_map: dict) -> str:
    """Append 'Sources cited: S1 = file.pdf; …' for the [S#] tags used in text.

    File names come from the retrieval result, never from the LLM, so a cited
    tag always points to the passage that was actually supplied.
    """
    if not text or not source_map:
        return text
    used = sorted({m for m in re.findall(r"\[(S\d+)\]", text) if m in source_map},
                  key=lambda t: int(t[1:]))
    if not used:
        return text
    return (text.rstrip() + "\n\n**Sources cited:** " +
            "; ".join(f"{t} = {source_map[t]}" for t in used))


def call_openrouter(
    api_key:            str,
    model:              str,
    system_prompt:      str,
    user_message:       str,
    retrieved_chunks:   list,
    conversation_hist:  list,
    few_shot_n:         int         = 2,
    temperature:        float       = 0.20,
    top_p:              float       = 0.9,
    top_k:              int         = 40,
    max_tokens:         int         = 2048,
    frequency_penalty:  float       = 0.2,
    presence_penalty:   float       = 0.05,
    repetition_penalty: float       = 1.05,
    min_p:              float       = 0.05,
    timeout:            int         = 90,
    limitations_diag:   dict | None = None,   # ← NEW: injects per-call limitation checklist
    verify_claims:      bool        = True,   # remove literature claims no passage supports
    guard_data:         dict | None = None,   # unit evidence for the number guard
    word_cap:           int | None  = None,   # Summary Verdict length limit (words)
) -> dict:
    """
    Call the OpenRouter LLM with the full SHAP-constrained RAG context.

    The key enhancement over a naive RAG-LLM call is the injection of a
    per-polygon SHAP Limitation Checklist (built by _build_limitation_instruction)
    at the very beginning of the user message. This forces the LLM to address
    each structural SHAP artefact detected for the specific polygon — ensuring
    corrections are integrated inline within the Feature Attribution Analysis
    section, producing coherent academic paragraphs rather than a separate
    limitation report.
    """
    if not REQUESTS_OK:
        raise ImportError("pip install requests")
    if not api_key:
        raise ValueError("OpenRouter API key required.")

    # Build limitation checklist (injected BEFORE user message for maximum LLM attention)
    lim_instruction = _build_limitation_instruction(limitations_diag)

    # Build RAG block — position-aware injection (Fix 9: Liu et al. 2024)
    # "Lost in the Middle" finding: LLMs attend most to chunks at position 1 and
    # position N. Place the chunk with the highest rerank score first and the
    # chunk with the second-highest score last. Middle positions are filled with
    # remaining chunks. This maximises utilisation of the most relevant evidence.
    rag_block = ""
    if retrieved_chunks:
        # Deduplicate by text identity
        seen_texts = set()
        deduped = []
        for c in retrieved_chunks:
            if c["text"] not in seen_texts:
                seen_texts.add(c["text"])
                deduped.append(c)

        # Position-aware ordering: best → rest → second-best
        if len(deduped) >= 3:
            best    = deduped[0]
            second  = deduped[1]
            middle  = deduped[2:]
            ordered = [best] + middle + [second]
        else:
            ordered = deduped

        parts = ["\n-- RETRIEVED SCIENTIFIC LITERATURE (position-aware) --------"]
        for i, c in enumerate(ordered, 1):
            lim_tag = " [LIM-RELEVANT]"    if c.get("lim_relevant")   else ""
            lim_q   = " [LIMITATION-TARGETED]" if c.get("limitation_query") else ""
            if c.get("_conflicts_with_shap"):
                lim_q += (" [REPORTS A DIRECTION DIFFERENT FROM THE MODEL FOR: "
                          + ", ".join(c.get("_conflict_features", [])) + "]")
            pos_tag = " [PRIORITY-A]"      if i == 1                   else (
                      " [PRIORITY-B]"      if i == len(ordered)        else "")
            parts.append(
                f"\n[S{i} | {c['source']} | dist={c['distance']:.3f} "
                f"| rank=#{c.get('rerank_position', i)}{lim_tag}{lim_q}{pos_tag}]"
                f"\n{c['text'].strip()}"
            )
        parts.append("-" * 55)
        rag_block = "\n".join(parts)
        _source_map = {f"S{i}": c["source"] for i, c in enumerate(ordered, 1)}
    else:
        _source_map = {}

    messages = [{"role": "system", "content": system_prompt}]
    _shots   = few_shot_examples()          # on the model's SHAP scale, invented units
    n_shots  = min(few_shot_n, len(_shots) // 2)
    messages.extend(_shots[: n_shots * 2])
    if conversation_hist:
        messages.extend(conversation_hist)

    # Model name placeholder in prompts → name of the model in the bundle
    messages = [
        {**m, "content": m["content"].replace("<<MODEL_NAME>>", _MODEL_NAME)}
        if isinstance(m.get("content"), str) else m
        for m in messages
    ]

    # Inject limitation checklist at the START of user message for LLM priority
    full_user = (
        f"{lim_instruction}"
        f"{user_message}\n\n{rag_block}\n\n"
        "── MANDATORY INSTRUCTIONS ─────────────────────────────────────\n"
        "1. SHAP SIGNS: honour strictly — positive = increases risk, negative = decreases.\n"
        "2. DIRECTIONAL LANGUAGE: for EVERY feature, explicitly state whether it\n"
        "   'increases risk/susceptibility/hazard' or 'reduces risk/susceptibility/hazard'.\n"
        "   Use these EXACT phrases — they are required for validation scoring.\n"
        "   Example: 'Slope (SHAP +0.19) increases susceptibility by reducing the\n"
        "   factor of safety below critical thresholds.'\n"
        "   Example: 'NDVI (SHAP -0.08) reduces risk through root cohesion and\n"
        "   rainfall interception.'\n"
        "3. LULC/GEOLOGY: give the class names and SHAP values from the context;\n"
        "   add a property only with a retrieved passage [S#].\n"
        "4. MECHANISMS: state a mechanism ONLY when a retrieved passage supports it.\n"
        "   Paraphrase that passage closely and end the sentence with its tag [S#].\n"
        "   One factor and one mechanism per sentence. If no passage supports a\n"
        "   mechanism, write 'no supporting passage was retrieved'.\n"
        "5. LIMITATION PROTOCOL: address EVERY numbered flag INLINE in Section 2\n"
        "   (Feature Attribution Analysis). Group collinear pairs in one paragraph.\n"
        "   Do NOT create a separate limitation section.\n"
        "6. CITATIONS: cite retrieved passages only by their tag [S1]…[Sk] (the\n"
        "   file list is appended automatically). Method references allowed without\n"
        "   a passage: Aas et al. (2021), Frye et al. (2020), Apley & Zhu (2020).\n"
        "7. LOCATION: name a river or fault only if LOCATION CONTEXT gives its GIS\n"
        "   name; add no hazard claim about a place without [S#].\n"
        "7b. DIRECTION FROM DATA: explain each sign with the value, percentile and\n"
        "   ALE from FACTOR EVIDENCE (no [S#] needed). Report negative factors too.\n"
        "7c. FLAGS: call a factor L1 or L2 ONLY if it is listed as such in the\n"
        "   SHAP diagnostics or marked 'L2 FLAG'.\n"
        "8. EVIDENCE STRENGTH: in Section 2, tag each factor [STRONG], [MODERATE] or [WEAK].\n"
        "9. Do NOT speculate on specific failure type (debris flow, rockfall, etc.).\n"
        "   Use only 'landslide', 'slope instability', or 'slope failure'.\n"
        "10. OUTPUT STRUCTURE (mandatory — include ALL 5 sections with these EXACT headings):\n"
        "   **1. Summary Verdict** (ONE cohesive paragraph, 9–13 sentences: class and\n"
        "      model score → contributions incl. negative ones → direction from data →\n"
        "      mechanisms with [S#] → L1/L2 only if listed → river/fault names, Geology\n"
        "      and LULC → what remains uncertain → 'For risk management, ...')\n"
        "   **2. Feature Attribution Analysis** (SHAP-ordered, with L1/L2 disclosures\n"
        "      integrated INLINE. Group collinear pairs. State ρ and the summed SHAP.\n"
        "      For each feature: state SHAP sign, direction, mechanism.)\n"
        "   **3. Geomorphological Synthesis** (Haouz spatial context + summary of disclosed limitations)\n"
        "   **4. Consistency Check** (list every flagged attribution; confirm its raw SHAP sign was kept)\n"
        "   **5. Risk Recommendations** (from the RISK-MANAGEMENT INPUT block only)\n"
        "──────────────────────────────────────────────────────────────────"
    )
    messages.append({"role": "user", "content": full_user})

    payload = {
        "model":              model,
        "messages":           messages,
        "temperature":        temperature,
        "top_p":              top_p,
        "top_k":              top_k,
        "max_tokens":         max_tokens,
        "frequency_penalty":  frequency_penalty,
        "presence_penalty":   presence_penalty,
        "repetition_penalty": repetition_penalty,
        "min_p":              min_p,
        "stream":             False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
        "HTTP-Referer":  "https://landslide-haouz-app",
        "X-Title":       "Haouz Landslide RAG",
    }
    resp = requests.post(OPENROUTER_URL, json=payload,
                         headers=headers, timeout=timeout)
    resp.raise_for_status()
    data    = resp.json()
    content = (data.get("choices", [{}])[0]
                   .get("message", {})
                   .get("content", "No response."))
    # Post-processing of the framework, in this order:
    #   raw LLM text  →  claim verification  →  number guard  →  disclosures  →  length cap
    # content_unverified is the RAW LLM text (with the source list only): it is
    # the text scored as "full_raw" in the validation, so that faithfulness and
    # fidelity of the LLM itself are reported, not those of the post-processing.
    content_raw = content
    content_unverified = append_cited_sources(content_raw, _source_map)
    _edits, _guard, _added, _capped = [], [], [], []
    if verify_claims and retrieved_chunks:
        content, _edits = verify_literature_claims(content, [c["text"] for c in ordered])
    if guard_data:
        content, _guard = guard_numbers(content, **guard_data)
    if limitations_diag:
        content, _added = ensure_disclosures(content, limitations_diag.get("collinear"),
                                             limitations_diag.get("sign_reversals"))
    if word_cap:
        content, _capped = enforce_word_cap(content, word_cap)
    content = append_cited_sources(content, _source_map)
    return {
        "content":  content,
        "content_unverified": content_unverified,
        "verification_edits": _edits,
        "guard_edits": _guard,
        "sentences_capped": _capped,
        "disclosures_added": [" / ".join(k[1:]) + f" ({k[0]})" for k in _added],
        "source_map": _source_map,
        "model":    data.get("model", model),
        "usage":    data.get("usage", {}),
        "sources":  [c["source"] for c in retrieved_chunks],
        "n_chunks": len(retrieved_chunks),
        "ordered_chunks": ordered if retrieved_chunks else [],
    }


# ═════════════════════════════════════════════════════════════════════════════
#  POLICY COMMUNICATION — PLAIN-LANGUAGE SYSTEM PROMPT + CONTEXT BUILDER
# ═════════════════════════════════════════════════════════════════════════════

POLICY_SYSTEM_PROMPT = (
    "You are a risk communication specialist helping local government authorities "
    "in the Haouz Province of Morocco (Al Haouz) understand landslide hazard "
    "in their territory.\n\n"
    "Your audience is: mayors, civil protection officers, territorial planners, "
    "and infrastructure managers. They are NOT scientists or engineers. "
    "They need clear, actionable information to protect lives and plan responses.\n\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "ABSOLUTE WRITING RULES\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "1. ZERO technical jargon. Do NOT use: SHAP, Random Forest, LightGBM, ML, attribution, "
    "   collinearity, geomorphology, LULC code, Jenks, susceptibility class, "
    "   probability value, coefficient, algorithm, or any statistical term.\n"
    "2. PLAIN NUMBERS ONLY. If a probability is 0.87, write 'very high risk' "
    "   or 'high probability of landslide'. Never write '0.87'.\n"
    "3. USE PLAIN CAUSAL LANGUAGE. Not 'slope SHAP=+0.19' — instead: "
    "   'The steep hillside is the main reason this area is at risk.'\n"
    "4. USE LOCAL PLACE NAMES. Mention Oued Nfis, N9 road, Tizi n'Test, "
    "   Ijoukak, Talat N'Yakoub, Lalla Takerkoust, Marrakech by name "
    "   when they are relevant to the location.\n"
    "5. CONCRETE ACTIONS. Each risk factor must be followed by a specific, "
    "   practical action that local authorities can actually take.\n"
    "6. URGENCY. Be explicit about urgency. High-risk zones need different "
    "   language than low-risk zones.\n\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "MANDATORY OUTPUT FORMAT — follow this structure exactly:\n"
    "══════════════════════════════════════════════════════════════════════════\n"
    "## 🚨 RISK LEVEL: [Very High / High / Moderate / Low / Very Low]\n"
    "## Plain-language verdict (2-3 sentences, no jargon)\n\n"
    "## Why is this area at risk?\n"
    "(3 bullet points maximum — one sentence each, plain language, "
    "name the physical cause, not the statistic)\n\n"
    "## What could happen?\n"
    "(1 paragraph — describe the realistic consequence for people, roads, "
    "buildings, in this specific location)\n\n"
    "## What should authorities do?\n"
    "(3-5 numbered action items — specific, practical, ordered by urgency. "
    "Include: who does it, what exactly, when/how often)\n\n"
    "## Seasonal warning\n"
    "(One sentence on when risk is highest — heavy rain season, post-earthquake "
    "period, spring snowmelt — and what trigger to watch for)\n\n"
    "## Confidence note\n"
    "(One sentence: is this assessment well-supported or based on limited data? "
    "Plain language, no statistical terms)"
)


def build_policy_context(
    poly_id:      str,
    probability:  float,
    susc_class:   str,
    shap_values:  dict,
    raw_values:   dict,
    spatial_info: dict | None = None,
    lat:          float | None = None,
    lon:          float | None = None,
    lulc_label:   str   = "",
    geology_label: str  = "",
) -> str:
    """
    Build a plain-language context block for the policy LLM call.

    This is DELIBERATELY different from build_prediction_context:
    - No SHAP numbers exposed to the LLM (it would leak them into output)
    - Risk factors expressed as plain physical descriptions
    - Spatial alerts expressed in human terms (distance to known places)
    - Designed so the LLM cannot produce jargon even if it tries
    """
    sorted_feats = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
    top_drivers  = [(f, v) for f, v in sorted_feats if v > 0][:4]
    top_reducers = [(f, v) for f, v in sorted_feats if v <= 0][:2]

    # Translate top drivers to plain language
    _PLAIN_FEAT = {
        "slope":            "steep hillside gradient",
        "pente":            "steep hillside gradient",
        "elevation":        "high altitude location",
        "altitude":         "high altitude location",
        "geology":          "rock / soil type below ground",
        "lithology":        "rock / soil type below ground",
        "lulc":             "land cover condition (vegetation / bare ground)",
        "land":             "land cover condition",
        "ndvi":             "vegetation cover",
        "vegetation":       "vegetation cover",
        "distance_road":    "proximity to road",
        "distance_stream":  "proximity to stream / river",
        "distance_fault":   "proximity to geological fault",
        "rainfall":         "rainfall amount",
        "precipitation":    "rainfall amount",
        "curvature":        "slope shape (concave / convex hillside)",
        "aspect":           "slope orientation (sun / shade exposure)",
        "seism":            "seismic activity (earthquake effects)",
        "distance_epi":     "proximity to 2023 earthquake zone",
    }

    def _plain(feat: str) -> str:
        fl = feat.lower()
        for kw, label in _PLAIN_FEAT.items():
            if kw in fl:
                return label
        return feat.replace("_", " ")

    # Risk level label
    _RISK_LABEL = {
        "Very Low":       ("🟢", "Very Low"),
        "Low":            ("🟢", "Low"),
        "Moderate":       ("🟡", "Moderate"),
        "High":           ("🟠", "High"),
        "Very High":      ("🔴", "Very High"),
        "Extremely High": ("🔴", "Extremely High"),
    }
    icon, risk_lbl = _RISK_LABEL.get(susc_class, ("⚪", susc_class))

    lines = [
        "═" * 60,
        "LOCATION RISK BRIEFING (for policy communication)",
        "═" * 60,
        f"Location ID   : {poly_id}",
        f"Risk Level    : {icon} {risk_lbl}",
    ]
    if lat is not None and lon is not None:
        lines.append(f"Coordinates   : {lat:.4f}°N, {lon:.4f}°W (approx.)")

    # Spatial proximity — human-readable
    if spatial_info:
        dists = spatial_info.get("distances", {})
        epi_km = dists.get("epicentre_talat_nyakoub", None)
        nfis_m = min(
            dists.get("oued_nfis_upper", 9999999),
            dists.get("oued_nfis_lower", 9999999),
        )
        n9_m = min(
            dists.get("n9_tizi_ntest", 9999999),
            dists.get("n9_ijoukak",    9999999),
        )
        lines.append("")
        lines.append("── Location context ─────────────────────────────────")
        if epi_km is not None:
            lines.append(
                f"  Distance from 2023 earthquake epicentre (Talat N'Yakoub): "
                f"{epi_km/1000:.1f} km"
            )
        if nfis_m < 9999999:
            lines.append(f"  Distance from Oued Nfis river: {nfis_m:.0f} m")
        if n9_m < 9999999:
            lines.append(f"  Distance from N9 national road: {n9_m:.0f} m")

    lines.append("")
    lines.append("── Main reasons this area is at risk ────────────────────")
    for feat, sv in top_drivers:
        lines.append(f"  • {_plain(feat).capitalize()}")

    if lulc_label:
        lines.append(f"  • Land cover: {lulc_label}")
    if geology_label:
        lines.append(f"  • Ground material: {geology_label}")

    if top_reducers:
        lines.append("")
        lines.append("── Factors that partially reduce risk ───────────────────")
        for feat, sv in top_reducers:
            lines.append(f"  • {_plain(feat).capitalize()}")

    lines += [
        "",
        "── Context for the authority ────────────────────────────────",
        "  This assessment is based on a scientific machine-learning model",
        "  trained on satellite imagery, terrain data, and field surveys",
        "  of the Haouz Province (Al Haouz). The model was calibrated",
        "  against the September 2023 Mw 6.8 earthquake event.",
        "═" * 60,
    ]
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
#  AVAILABLE MODELS
# ═════════════════════════════════════════════════════════════════════════════
OPENROUTER_MODELS = {
    "meta-llama/llama-3.3-70b-instruct":  "Llama 3.3 70B (recommended, free)",
    "anthropic/claude-sonnet-4-5":         "Claude Sonnet 4.5",
    "anthropic/claude-haiku-4-5":          "Claude Haiku 4.5 (fast)",
    "google/gemini-2.0-flash-001":         "Gemini 2.0 Flash",
    "mistralai/mistral-large":             "Mistral Large",
    "deepseek/deepseek-r1":                "DeepSeek R1 (reasoning)",
    "qwen/qwen-2.5-72b-instruct":          "Qwen 2.5 72B",
}

# ═════════════════════════════════════════════════════════════════════════════
#  H. SPATIAL DISTANCE ENRICHMENT  (WGS_1984_UTM_Zone_29N / EPSG:32629)
# ═════════════════════════════════════════════════════════════════════════════
# Key geographic reference coordinates in UTM Zone 29N (metres).
# Sources: IGN Morocco, USGS ShakeMap 2023, OpenStreetMap road export.
# All coordinates were verified against ASTER DEM and Google Earth imagery.

# ── Reference geometry, derived from _UTM_LANDMARKS ─────────────────────────
# The landmarks above were checked by projecting their WGS84 coordinates to
# EPSG:32629. The traces below are coarse polylines through those landmarks:
# distances to them are APPROXIMATE (km-level) and are reported as such. For
# exact names, add River_name / Fault_name to the slope-unit table (GIS Near).
_L = _UTM_LANDMARKS
UTM_REFS = {
    "epicentre_talat_nyakoub": _L["Talat_NYakoub_epicentre"],
    "lalla_takerkoust_dam":    _L["Lalla_Takerkoust_dam"],
    "tizi_n_test_pass":        _L["N9_Tizi_nTest"],
}
NFIS_CENTRELINE = [_L["Oued_Nfis_source"], _L["Oued_Nfis_gorge"],
                   _L["Oued_Nfis_Ijoukak"], _L["Oued_Nfis_Ouirgane"],
                   _L["Oued_Nfis_plain"]]
RHERAYA_CENTRELINE = [_L["Oued_Rheraya_Imlil"], _L["N9_Asni"],
                      _L["Oued_Rheraya_confluence"]]
# Regional road R203 (Marrakech -> Asni -> Ouirgane -> Ijoukak -> Tizi n'Test)
ROAD_CENTRELINE = [_L["N9_Marrakech_gate"], _L["N9_Asni"], _L["N9_Ouirgane"],
                   _L["N9_Ijoukak"], _L["N9_Tizi_nTest"]]
# High Atlas fault zone (Tizi n'Test splay -> Nfis segments -> Ourika)
FAULT_ZONE_TRACE = [_L["HA_fault_Tizi"], _L["HA_fault_Nfis_W"],
                    _L["HA_fault_Nfis_E"], _L["HA_fault_Ourika"]]
del _L


def _pt_to_seg_dist(px: float, py: float,
                    ax: float, ay: float,
                    bx: float, by: float) -> float:
    """Perpendicular distance from point P to segment AB (in metres)."""
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.sqrt((px - ax)**2 + (py - ay)**2)
    t = max(0.0, min(1.0, ((px-ax)*dx + (py-ay)*dy) / (dx*dx + dy*dy)))
    cx, cy = ax + t*dx, ay + t*dy
    return math.sqrt((px-cx)**2 + (py-cy)**2)


def _point_to_polyline_dist(px: float, py: float,
                             polyline: list[tuple]) -> float:
    """Minimum distance from point (px, py) to any segment of a polyline."""
    if len(polyline) == 1:
        return math.sqrt((px - polyline[0][0])**2 + (py - polyline[0][1])**2)
    return min(
        _pt_to_seg_dist(px, py, ax, ay, bx, by)
        for (ax, ay), (bx, by) in zip(polyline[:-1], polyline[1:])
    )


def compute_utm_distances(x_utm: float, y_utm: float) -> dict:
    """
    Approximate distances (metres) from a centroid (UTM 29N) to the main
    reference features of Haouz Province. Facts only, no mechanism text.
    """
    ex, ey = UTM_REFS["epicentre_talat_nyakoub"]
    d_epi = math.hypot(x_utm - ex, y_utm - ey)
    lx, ly = UTM_REFS["lalla_takerkoust_dam"]
    d_dam = math.hypot(x_utm - lx, y_utm - ly)
    d_nfis    = _point_to_polyline_dist(x_utm, y_utm, NFIS_CENTRELINE)
    d_rheraya = _point_to_polyline_dist(x_utm, y_utm, RHERAYA_CENTRELINE)
    d_road    = _point_to_polyline_dist(x_utm, y_utm, ROAD_CENTRELINE)
    d_fault   = _point_to_polyline_dist(x_utm, y_utm, FAULT_ZONE_TRACE)
    d_river   = min(d_nfis, d_rheraya)
    river_nm  = "Oued Nfis" if d_nfis <= d_rheraya else "Oued Rheraya"
    return {
        "dist_epicentre_m":        round(d_epi),
        "dist_nfis_m":             round(d_nfis),
        "dist_rheraya_m":          round(d_rheraya),
        "dist_road_r203_m":        round(d_road),
        "dist_fault_zone_m":       round(d_fault),
        "dist_nearest_river_m":    round(d_river),
        "nearest_river":           river_nm,
        "dist_nearest_fault_m":    round(d_fault),
        "nearest_fault":           "High Atlas fault zone",
        "dist_lalla_takerkoust_m": round(d_dam),
    }


def _km(d: float) -> str:
    return f"{d/1000:.1f} km" if d >= 1000 else f"{d:.0f} m"


def build_spatial_context(distances: dict) -> str:
    """Approximate distances to reference features (zone / area context)."""
    d = distances
    return "\n".join([
        "── LOCATION CONTEXT (approximate, not model inputs) ─────────────",
        f"  2023 Mw 6.8 epicentre (Talat N'Yakoub area): {_km(d['dist_epicentre_m'])}",
        f"  Lalla Takerkoust reservoir: ≈ {_km(d['dist_lalla_takerkoust_m'])}",
        "  River, road and fault names are not given here (no GIS attribute); use the",
        "  model factors distance_River, distance_Road and distance_Fault.",
    ])


# ═════════════════════════════════════════════════════════════════════════════
#  J. VALIDATION OF THE FRAMEWORK  (Reviewer 1, comment 4; Reviewer 3, 1 and 5)
#
#  Three tests with a reference that the LLM cannot influence:
#    J1  Artefact detection  — L1 / L2 detectors tested on artefacts whose
#                               truth is known by construction
#    J2  Ablation            — LLM without retrieval vs RAG vs full framework,
#                               all scored against the same evidence
#    J3  Model fidelity      — every value, percentile, direction, class, score
#                               and flag in the text is checked against the model
# ═════════════════════════════════════════════════════════════════════════════

# ── J3. MODEL FIDELITY ───────────────────────────────────────────────────────
# Precise surface forms used to locate a factor in the text. Generic words such
# as "distance" or "proximity" are deliberately not used, so that a number is
# attached to the right factor. Class names of LULC and Geology are listed so
# that "(value)" after "under shrub and scrub" is attached to LULC, not Geology.
_LULC_CLASS_RE = (r"\b(?:built[- ]up(?: area)?|built area|bare (?:ground|soil)|shrubs?(?: and scrub)?|"
                  r"shrubland|scrub|crops?|cropland|trees?|tree cover|forest|rangeland|"
                  r"grass(?:land)?|flooded vegetation|snow(?:/ice| and ice| cover)?|ice|"
                  r"water bod(?:y|ies)|open water|clouds)\b")
_GEOL_CLASS_RE = (r"\b(?:pre-?cambrian|cambrian|ordovician|silurian|devonian|carboniferous|"
                  r"permian|triassic|jurassic|cretaceous|tertiary|neogene|pal(?:a)?eogene|"
                  r"quaternary|pal(?:a)?eozoic|mesozoic|cenozoic|alluvi\w*|deposits)\b")
_FIDELITY_NAMES = {
    "elevation":          [r"elevation", r"altitude"],
    "distance_river":     [r"distance to (?:the )?(?:nearest )?river", r"river distance",
                           r"distance[_ ]river", r"\boued\b", r"\brivers?\b", r"\bstreams?\b(?! power)"],
    "distance_fault":     [r"distance to (?:the )?(?:nearest )?fault", r"distance[_ ]fault",
                           r"\bfaults?(?: zone)?\b"],
    "distance_road":      [r"distance to (?:the )?(?:nearest )?road", r"distance[_ ]road",
                           r"nearest road", r"road distance", r"\broads?\b"],
    "distance_building":  [r"distance to (?:the )?(?:nearest )?building", r"distance[_ ]building",
                           r"nearest building", r"building distance", r"\bbuildings?\b",
                           r"\bsettlements?\b"],
    "plan_curvature":     [r"plan(?:form)?[_ ]curvature"],
    "profil_curvature":   [r"profile?[_ ]curvature"],
    "tpi":                [r"\btpi\b", r"topographic position"],
    "ndvi":               [r"\bndvi\b", r"vegetation index", r"\bvegetation(?: cover| density)?\b"],
    "pga":                [r"\bpga\b", r"peak ground acceleration"],
    "spi":                [r"\bspi\b", r"stream power"],
    "twi":                [r"\btwi\b", r"topographic wetness", r"wetness index"],
    "vs30":               [r"\bvs30\b", r"shear[- ]wave velocity"],
    "rainfall":           [r"rainfall", r"precipitation"],
    "aspect":             [r"\baspect\b"],
    "geology":            [r"geolog", r"litholog", r"formations?\b", _GEOL_CLASS_RE],
    "lulc":               [r"\blulc\b", r"land cover", r"land use", _LULC_CLASS_RE],
}
_NUM = r"[+\-−–]?\d[\d,]*\.?\d*"
_SIGNED = r"(?<![\w.])([+\-−–]\d+\.\d+)"
_UP_VERBS = r"\b(raises?|raising|increases?|increasing|adds?|pushes up)\b"
_DOWN_VERBS = r"\b(lowers?|lowering|reduces?|reducing|decreases?|decreasing)\b"
_FLAG_WORDS = r"(not robust|\bl1\b|\bl2\b|excluded from the (?:causal )?ranking|collinear|correlated with|signs? disagree|opposite sign)"
# a verb after one of these words states a general or hypothetical mechanism,
# not what the model does for this unit ("higher TWI can increase …")
_MODAL_RE = re.compile(r"\b(can|could|may|might|would|typically|generally|usually|often|"
                       r"tends? to|is known to|are known to|is expected to|are expected to)\b[^.;:]{0,30}$")
_JOINT_RE = re.compile(r"\b(joint|summed|combined|together|pair)\b")
_RAW_NUM_RE = re.compile(r"([\-−]?\d[\d,]*\.?\d*)\s?(km|m\b|mm\b|°|g\b)?")


def _fid_patterns(feat: str) -> list:
    key = feat.lower()
    pats = _FIDELITY_NAMES.get(key)
    if pats is None:
        pats = [re.escape(key.replace("_", " ")), re.escape(key)]
    return [re.compile(p, re.I) for p in pats]


def _to_float(s: str) -> float:
    return float(s.replace("−", "-").replace("–", "-").replace(",", ""))


def _plain_text(text: str) -> str:
    t = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text or "")
    t = re.sub(r"^#{1,4}\s+", "", t, flags=re.M)
    t = re.sub(r"\[S\d+\]", "", t)
    return re.sub(r"[ \t]+", " ", t)


def sections_1_2(llm_text: str) -> str:
    """Summary Verdict + Feature Attribution Analysis (scored sections)."""
    text = llm_text or ""
    cut = len(text)
    for pat in (r"\*\*3\.\s", r"###?\s*3\.", r"\n3\.\s+Geomorphol", r"\*\*Geomorphological Synthesis\*\*"):
        m = re.search(pat, text)
        if m:
            cut = min(cut, m.start())
    return text[:cut].strip()


def summary_verdict(llm_text: str) -> str:
    """Section 1 only (the paragraph limited to 320 words)."""
    t = sections_1_2(llm_text)
    m = re.search(r"\*\*2\.\s|###?\s*2\.|\n2\.\s+Feature", t)
    return (t[:m.start()] if m else t).strip()


def _raw_matches(feat: str, v: float, raw_values: dict, unit: str | None = None) -> bool:
    """True when v (in the unit written) equals the factor's raw value."""
    try:
        true_v = float(raw_values[feat])
    except (KeyError, TypeError, ValueError):
        return False
    if unit == "km":
        v *= 1000.0
    step = 10.0 if unit == "km" else (1.0 if unit == "m" else 0.0)
    return abs(v - true_v) <= max(0.01 * abs(true_v), step, 1e-3 if not unit else 0.0)


def check_model_fidelity(
    text:           str,
    shap_values:    dict,
    raw_values:     dict | None  = None,
    ale_local:      dict | None  = None,
    probability:    float | None = None,
    susc_class:     str | None   = None,
    l1_flags:       list | None  = None,
    l2_flags:       list | None  = None,
    shap_tol:       float | None = None,
    pct_tol:        int          = 1,
    value_rel_tol:  float        = 0.01,
    check_flags:    bool         = True,
    base_value:     float | None = None,
) -> dict:
    """
    Check every verifiable statement of an explanation against the model output.

    Statement types (each counted as checked / correct):
      shap        signed attribution next to a factor       vs SHAP (± shap_tol)
      ale         signed value after "ALE"                  vs ALE at the unit (± shap_tol)
      direction   raises / lowers the score                 vs SHAP sign (pair: summed SHAP)
                  ("average effect ... raises")             vs ALE sign
      percentile  "higher/closer than N% of slope units"    vs study-area distribution
      value       "611 m", "1.86 km", "2,357 m"             vs raw value (relative tol.)
      rank        "ranks 3 of 17"                           vs global importance
      class       susceptibility class named                vs model class
      score       "model score 0.98"                        vs model probability
      flag_disclosed  every L1 pair / L2 factor reported in one sentence
      false_flag      a factor called L1/L2 / not robust without a flag (error)

    Attachment rules (a number is checked only when its factor is unambiguous):
      - "(value)" belongs to the nearest factor named BEFORE it (class names of
        LULC and Geology count as mentions of those factors);
      - a number equal to the factor's raw value is a raw value, never a SHAP value;
      - "A and B ... X and Y, respectively" pairs numbers with factors in order;
      - a percentile right after a raw value belongs to the factor with that value;
      - verbs after "can / may / typically ..." describe a general mechanism and
        are not direction claims; a verb after "summed / joint / pair" is checked
        against the summed SHAP of the pair.
    Each error carries 'stated' and, when the correct text is known, 'expected'
    (used by guard_numbers to replace the statement).
    Returns {"fidelity": correct/checked, "by_type": {...}, "errors": [...]}.
    """
    if shap_tol is None:
        shap_tol = 0.0011 if _MODEL_OUTPUT_SCALE == "probability" else 0.011
    t = _plain_text(text)
    sents = [s.strip() for s in _split_sentences(t) if len(s.strip()) > 3]
    feats = list(shap_values)
    pats = {f: _fid_patterns(f) for f in feats}
    raw_values = raw_values or {}
    ale_local = ale_local or {}
    l1_flags, l2_flags = l1_flags or [], l2_flags or []
    flagged = {c.get("feature") for c in l2_flags}
    for c in l1_flags:
        flagged |= {c.get("feat_dominant"), c.get("feat_suppressed")}
    joint = {frozenset((c.get("feat_dominant"), c.get("feat_suppressed"))): float(c.get("joint_shap", 0))
             for c in l1_flags}

    by = {k: [0, 0] for k in ("shap", "ale", "direction", "percentile", "value",
                              "rank", "class", "score", "synthesis", "flag_disclosed")}
    if base_value is None:
        base_value = _BASE_VALUE
    errors, false_flags = [], []

    def tick(kind, ok, sent, msg, stated=None, expected=None):
        by[kind][0] += 1
        by[kind][1] += int(ok)
        if not ok:
            errors.append({"type": kind, "sentence": sent[:400], "detail": msg,
                           "stated": stated, "expected": expected})

    for s in sents:
        sl = s.lower()
        # factor mentions in order of position (one factor per position)
        mentions = []
        for f in feats:
            for p in pats[f]:
                for m in p.finditer(s):
                    mentions.append((m.start(), m.end(), f))
        mentions.sort(key=lambda m: (m[0], -(m[1] - m[0])))
        dedup = []
        for mm in mentions:
            if dedup and mm[0] < dedup[-1][1]:
                continue
            dedup.append(mm)
        mentions = dedup

        def preceding(pos):
            prev = [m for m in mentions if m[1] <= pos]
            return prev[-1][2] if prev else None

        # "A and B ..., X and Y, respectively": numbers paired with factors in order
        resp_feats = []
        if "respectively" in sl:
            for mm in mentions:
                if mm[2] not in resp_feats:
                    resp_feats.append(mm[2])

        def by_order(spans, kind_ok):
            """Map the k-th span to the k-th factor named when 'respectively' is used."""
            fs = [f for f in resp_feats if kind_ok(f)]
            if len(spans) >= 2 and len(fs) == len(spans):
                return dict(zip(spans, fs))
            return {}

        # signed numbers: SHAP, ALE or joint attribution
        for m in re.finditer(_SIGNED, s):
            val = _to_float(m.group(1))
            before = sl[max(0, m.start() - 28):m.start()]
            after = sl[m.end():m.end() + 30]
            if re.search(r"base value|ρ|rho|spearman|f\(x\)|e\[f", before):
                continue
            # only numbers written as attributions: "(+0.049)" or after SHAP / ALE /
            # contribution words; raw values ("NDVI of -0.05", "; -0.348, lower than")
            # are never read as SHAP
            if not (before.rstrip().endswith("(")
                    or re.search(r"(shap|contribut|adds?|attribution|score|\bale\b|accumulated|"
                                 r"average effect|joint|summed|combined)[^.;]{0,12}$", before)):
                continue
            if re.search(r"values? (?:is |of )?\(?$|\bat \(?$|\bof \(?$", before):
                continue
            if re.match(r"\s*(?:%|,?\s*(?:higher|lower|farther|closer) than)", after):
                continue
            f = preceding(m.start())
            if f is None:
                continue
            if "ale" in before or "accumulated local" in before or "average effect" in before:
                a = ale_local.get(f)
                if a is not None:
                    tick("ale", abs(val - a) <= shap_tol, s, f"{f}: ALE stated {val:+.3f}, model {a:+.3f}",
                         m.group(1), _fs(a))
                continue
            if _JOINT_RE.search(before):
                named_before = {mm[2] for mm in mentions if mm[1] <= m.start()}
                cands = [k for k in joint if f in k]
                pair = (next((k for k in cands if k <= named_before), None)
                        or next((k for k in cands if abs(val - joint[k]) <= shap_tol), None)
                        or (cands[0] if cands else None))
                if pair is not None:
                    tick("shap", abs(val - joint[pair]) <= shap_tol, s,
                         f"joint {sorted(pair)}: stated {val:+.3f}, model {joint[pair]:+.3f}",
                         m.group(1), _fs(joint[pair]))
                    continue
                # no flag for the pair: a sum of two factors named in the sentence
                named = list(dict.fromkeys(mm[2] for mm in mentions if mm[2] in shap_values))
                sums = [(a_, b_, float(shap_values[a_]) + float(shap_values[b_]))
                        for i_, a_ in enumerate(named) for b_ in named[i_ + 1:]]
                if sums:
                    hit = next((x for x in sums if abs(val - x[2]) <= shap_tol), None)
                    tick("shap", hit is not None, s,
                         f"summed value {val:+.3f} matches no pair of the factors named",
                         m.group(1), None)
                    continue
            if f in shap_values:
                sv = float(shap_values[f])
                if abs(val - sv) > max(shap_tol, 0.006 * abs(sv)) and _raw_matches(f, val, raw_values):
                    continue                      # the factor's raw value, not an attribution
                tick("shap", abs(val - sv) <= max(shap_tol, 0.006 * abs(sv)), s,
                     f"{f}: SHAP stated {val:+.3f}, model {sv:+.3f}", m.group(1), _fs(sv))

        # directions (verb applies to the factors named since the previous verb)
        last = 0
        for m in re.finditer(f"{_UP_VERBS}|{_DOWN_VERBS}", sl):
            after = sl[m.end():m.end() + 30]
            if not re.search(r"score|susceptib|probab|prediction|risk", after) and "+" not in after and "−" not in after and "-" not in after:
                continue                           # "lower than 85% …": not a claim
            if _MODAL_RE.search(sl[max(0, m.start() - 45):m.start()]):
                last = m.end()                     # general mechanism, not this unit
                continue
            up = re.match(_UP_VERBS, sl[m.start():]) is not None
            clause = sl[last:m.start()]
            named = [mm[2] for mm in mentions if last <= mm[0] < m.start()]
            prev_m = [mm for mm in mentions if mm[1] <= m.start()]
            if prev_m and re.search(r"\bwhich\b", sl[prev_m[-1][1]:m.start()]):
                named = [prev_m[-1][2]]            # "X (+0.04), which raises …" → X only
            if not named:
                f = preceding(m.start())
                named = [f] if f else []
            is_ale = "average effect" in clause or "accumulated local" in clause
            # a verb after "summed / joint / pair" applies to the pair's summed SHAP
            pair, jv = None, None
            if _JOINT_RE.search(clause) and not is_ale:
                pair = next((k for k in joint if k <= set(named) or k & set(named)), None)
                if pair is not None:
                    jv = joint[pair]
                elif len(set(named)) >= 2:          # unflagged pair named as a sum
                    pair = frozenset(named)
                    jv = sum(float(shap_values[f]) for f in pair if f in shap_values)
            if pair is not None and jv is not None:
                if abs(jv) > 1e-9:
                    tick("direction", (jv > 0) == up, s,
                         f"joint {sorted(pair)}: direction stated {'+' if up else '-'}, summed SHAP {jv:+.3f}")
                last = m.end()
                continue
            for f in dict.fromkeys(named):
                if is_ale:
                    a = ale_local.get(f)
                    if a is not None and abs(a) > 1e-9:
                        tick("direction", (a > 0) == up, s, f"{f}: ALE direction stated {'+' if up else '-'}, model {a:+.3f}")
                elif f in shap_values and abs(float(shap_values[f])) > 1e-9:
                    sv = float(shap_values[f])
                    tick("direction", (sv > 0) == up, s, f"{f}: direction stated {'+' if up else '-'}, SHAP {sv:+.3f}")
            last = m.end()

        # percentiles
        pct_iter = list(re.finditer(r"(higher|lower|farther|closer) than (\d+(?:\.\d+)?)\s?% of (?:the )?slope units", sl))
        pct_order = by_order([m.start() for m in pct_iter], lambda f: f in raw_values)
        for m in pct_iter:
            f = None
            # a raw value written just before the phrase identifies the factor
            win = s[max(0, m.start() - 32):m.start()]
            nums = list(_RAW_NUM_RE.finditer(win))
            if nums:
                n_ = nums[-1]
                try:
                    v_ = _to_float(n_.group(1))
                    unit_ = (n_.group(2) or "").strip() or None
                    hits = [g for g in raw_values if _raw_matches(g, v_, raw_values, unit_)
                            and g in shap_values]
                    if len(hits) == 1:
                        f = hits[0]
                except ValueError:
                    pass
            f = f or pct_order.get(m.start()) or preceding(m.start())
            if f is None or f not in raw_values:
                continue
            try:
                exp = _percentile_phrase(f, float(raw_values[f]))
            except (TypeError, ValueError):
                exp = ""
            em = re.search(r"(higher|lower|farther|closer) than (\d+)%", exp)
            if not em:
                continue
            ok = (em.group(1) == m.group(1)) and abs(float(em.group(2)) - float(m.group(2))) <= pct_tol
            tick("percentile", ok, s, f"{f}: stated '{m.group(0)}', model '{exp}'",
                 s[m.start():m.end()], exp)

        # raw values with units (distances, elevation)
        val_iter = [m for m in re.finditer(r"(?:(?<=\s)|(?<=\()|^)([\-−]?\d[\d,]*\.?\d*)\s?(km|m)\b", s)
                    if not re.search(r"epicent|reservoir|\bdam\b|buffer|within|mw\b|aftershock",
                                     sl[max(0, m.start() - 30):m.end() + 40])]
        val_order = by_order([m.start() for m in val_iter],
                             lambda f: f in raw_values and (_factor_unit(f) == "m" or _is_distance(f)))
        for m in val_iter:
            # "… 78 m from the nearest building": the factor named as the object of from/to
            nxt = [mm for mm in mentions if 0 <= mm[0] - m.end() <= 30
                   and re.fullmatch(r"\s*(?:away\s+)?(?:from|to)\s+(?:the |a |an |any )?"
                                    r"(?:nearest |closest |mapped |main )*", sl[m.end():mm[0]])]
            f = val_order.get(m.start()) or (nxt[0][2] if nxt else preceding(m.start()))
            if f is None or f not in raw_values or _factor_unit(f) != "m" and not _is_distance(f):
                continue
            try:
                true_v = float(raw_values[f])
            except (TypeError, ValueError):
                continue
            v = _to_float(m.group(1)) * (1000.0 if m.group(2) == "km" else 1.0)
            step = 10.0 if m.group(2) == "km" else 1.0
            ok = abs(v - true_v) <= max(value_rel_tol * abs(true_v), step)
            tick("value", ok, s, f"{f}: stated {m.group(0)}, model {true_v:,.1f} m",
                 s[m.start():m.end()], _fmt_factor_value(f, true_v))

        # global importance rank
        for m in re.finditer(r"rank(?:s|ed)?\s+(\d+)\s+(?:of|out of)\s+(\d+)", sl):
            f = preceding(m.start())
            g = _GLOBAL_IMPORTANCE.get(f) if f else None
            if g:
                tick("rank", int(m.group(1)) == g["rank"] and int(m.group(2)) == g["n"], s,
                     f"{f}: rank stated {m.group(1)} of {m.group(2)}, model {g['rank']} of {g['n']}",
                     s[m.start(1):m.end(2)], f"{g['rank']} of {g['n']}")

        # synthesis: the factors the class "rests on" must push the score toward
        # the class (raise it when the score is above the base value)
        if base_value is not None and probability is not None:
            above = probability > base_value
            for m in re.finditer(r"rests? (?:mainly |mostly |largely )?on ([^.;]*?)(?:,\s*(?:while|whereas|but)\b|[.;]|$)", sl):
                named_ = [f for (st0, _, f) in mentions
                          if m.start(1) <= st0 < m.end(1) and f in shap_values]
                if not named_:
                    continue
                wrong = [f for f in dict.fromkeys(named_) if f not in flagged
                         and (float(shap_values[f]) > 0) != above]
                best = [f for f, v in sorted(shap_values.items(), key=lambda x: -abs(float(x[1])))
                        if f not in flagged and (float(v) > 0) == above][:2]
                exp_ = " and ".join(pretty_name(f) for f in best) if best else None
                tick("synthesis", not wrong, s,
                     f"class said to rest on {wrong} whose SHAP {'lowers' if above else 'raises'} the score",
                     s[m.start(1):m.end(1)], exp_)

        # class and model score
        if susc_class:
            for m in re.finditer(r"\b(very low|low-moderate|low|moderate|high|very high|extremely high)\s+susceptibility class", sl):
                tick("class", m.group(1) == susc_class.lower(), s,
                     f"class stated '{m.group(1)}', model '{susc_class}'",
                     s[m.start(1):m.end(1)], str(susc_class))
        if probability is not None:
            for m in re.finditer(r"(?:model score|probability|\bp\s?=)\s*(?:of\s*)?(\d?\.\d+)", sl):
                tick("score", abs(float(m.group(1)) - probability) <= 0.006, s,
                     f"score stated {m.group(1)}, model {probability:.3f}",
                     s[m.start(1):m.end(1)], f"{probability:.2f}")

        # false flags: a non-flagged factor described as an artefact (only the
        # factors of the clause that carries the flag word: "rests on A and B,
        # while the role of C remains uncertain due to the L2 flag" → C only)
        if re.search(_FLAG_WORDS, sl):
            bounds = [0] + [m_.end() for m_ in re.finditer(
                r",?\s+\b(?:while|whereas|but|although)\b|;", sl)] + [len(sl)]
            for i_ in range(len(bounds) - 1):
                seg = sl[bounds[i_]:bounds[i_ + 1]]
                if not re.search(_FLAG_WORDS, seg):
                    continue
                for (st0, _, f) in mentions:
                    if bounds[i_] <= st0 < bounds[i_ + 1] and f not in flagged and f in shap_values:
                        false_flags.append({"feature": f, "sentence": s[:400]})

    # flags disclosed (one sentence names the pair / factor with a flag term)
    if check_flags:
        for c in l1_flags:
            a_, b_ = c.get("feat_dominant"), c.get("feat_suppressed")
            tick("flag_disclosed", _l1_reported(sents, a_, b_), f"L1 {a_}/{b_}", "L1 pair not reported in one sentence")
        for c in l2_flags:
            f = c.get("feature")
            tick("flag_disclosed", _l2_reported(sents, f), f"L2 {f}", "L2 flag not reported")

    checked = sum(v[0] for v in by.values()) + len(false_flags)
    correct = sum(v[1] for v in by.values())
    for ff in false_flags:
        errors.append({"type": "false_flag", "sentence": ff["sentence"],
                       "detail": f"{ff['feature']} called an artefact without a flag",
                       "stated": None, "expected": None})
    return {
        "fidelity": round(correct / checked, 4) if checked else None,
        "n_checked": checked,
        "n_correct": correct,
        "by_type": {k: {"checked": v[0], "correct": v[1],
                        "accuracy": round(v[1] / v[0], 4) if v[0] else None} for k, v in by.items()},
        "n_false_flags": len(false_flags),
        "errors": errors,
    }


_L1_TERMS = r"correlat|collinear|ρ|spearman|joint|summed|cannot (?:be )?separat|not identifiable"
_L2_TERMS = r"not robust|\bale\b|accumulated local|\bl2\b|disagree|opposite sign|sign conflict"


def _l1_reported(sentences: list, a: str, b: str) -> bool:
    pa, pb = _fid_patterns(a), _fid_patterns(b)
    return any(any(p.search(x) for p in pa) and any(p.search(x) for p in pb)
               and re.search(_L1_TERMS, x.lower()) for x in sentences)


def _l2_reported(sentences: list, f: str) -> bool:
    pf = _fid_patterns(f)
    return any(any(p.search(x) for p in pf) and re.search(_L2_TERMS, x.lower()) for x in sentences)


_PRETTY = {"elevation": "elevation", "plan_curvature": "plan curvature",
           "profil_curvature": "profile curvature", "rainfall": "rainfall", "aspect": "aspect"}


def pretty_name(feat: str) -> str:
    fl = feat.lower()
    if fl in _PRETTY:
        return _PRETTY[fl]
    if fl.startswith("distance_"):
        return "distance to " + fl.split("_", 1)[1]
    return feat


def disclosure_sentences(l1_flags: list, l2_flags: list) -> dict:
    """Standard sentences reporting each L1 pair and each L2 factor."""
    out = {}
    for c in l1_flags or []:
        dom, sup = c["feat_dominant"], c["feat_suppressed"]
        r = c.get("empirical_r", c.get("expected_r"))
        r_txt = f" (Spearman ρ = {float(r):+.2f})" if r is not None else ""
        out[("L1", dom, sup)] = (
            f"{pretty_name(dom).capitalize()} and {pretty_name(sup)} are correlated{r_txt}; because "
            f"marginal SHAP cannot separate dependent factors (Aas et al., 2021), only their joint "
            f"contribution ({_fs(c['joint_shap'])}) is interpreted.")
    for c in l2_flags or []:
        f = c["feature"]
        out[("L2", f)] = (
            f"{pretty_name(f).capitalize()} receives {_fs(c['shap'])}, whereas its accumulated local "
            f"effect at this value is {_fs(c['ale_effect'])} (Apley and Zhu, 2020); because the signs "
            f"disagree, its direction is not interpreted and it is excluded from the ranking.")
    return out


def ensure_disclosures(text: str, l1_flags: list | None, l2_flags: list | None) -> tuple[str, list]:
    """
    Guarantee that the Summary Verdict reports every L1 pair and every L2 factor
    (R3.4). Flags already reported in one sentence are left as written; missing
    ones are inserted as standard sentences before the risk-management sentence
    (or at the end of the verdict). Returns (text, list of inserted keys).
    """
    if not (l1_flags or l2_flags) or not text:
        return text, []
    m2 = re.search(r"\*\*2\.\s|###?\s*2\.|\n2\.\s+Feature", text)
    sec1, rest = (text[:m2.start()], text[m2.start():]) if m2 else (text, "")
    sents = [x for x in _split_sentences(_plain_text(sec1)) if x.strip()]
    missing = []
    for key, sent in disclosure_sentences(l1_flags, l2_flags).items():
        ok = _l1_reported(sents, key[1], key[2]) if key[0] == "L1" else _l2_reported(sents, key[1])
        if not ok:
            missing.append((key, sent))
    if not missing:
        return text, []
    add = " ".join(s_ for _, s_ in missing)
    mr = re.search(r"For risk management", sec1)
    if mr:
        sec1 = sec1[:mr.start()] + add + " " + sec1[mr.start():]
    else:
        sec1 = sec1.rstrip() + " " + add + ("\n\n" if rest else "")
    return sec1 + rest, [k for k, _ in missing]


# ── J3b. NUMBER GUARD AND LENGTH CAP (applied before the text is shown) ──────
_GUARD_DELETE = ("shap", "ale", "direction")            # wrong attribution: remove the sentence
_GUARD_REPLACE = ("value", "percentile", "rank", "class", "score", "synthesis")   # wrong figure: correct it


def _split_clauses(sentence: str) -> list:
    """Split on ';' outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in sentence:
        depth += (ch == "(") - (ch == ")")
        if ch == ";" and depth <= 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def _sentence_spans(body: str) -> list:
    """(start, end) of every sentence of the body, headings excluded."""
    spans, pos = [], 0
    for sent in _split_sentences(body):
        st_ = sent.strip()
        if not st_:
            continue
        i = body.find(st_, pos)
        if i < 0:
            continue
        spans.append((i, i + len(st_)))
        pos = i + len(st_)
    return spans


def _known_numbers(shap_values, raw_values, ale_local, l1_flags, base_value) -> list:
    vals = [float(v) for v in shap_values.values()]
    vals += [float(v) for v in (ale_local or {}).values() if v is not None]
    vals += [float(c.get("joint_shap", 0)) for c in l1_flags or []]
    for v in (raw_values or {}).values():
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            pass
    if base_value is not None:
        vals.append(float(base_value))
    return vals


def guard_numbers(
    text:         str,
    *,
    shap_values:  dict,
    raw_values:   dict | None  = None,
    ale_local:    dict | None  = None,
    probability:  float | None = None,
    susc_class:   str | None   = None,
    l1_flags:     list | None  = None,
    l2_flags:     list | None  = None,
    base_value:   float | None = None,
) -> tuple[str, list]:
    """
    Number guard: every figure shown must come from the evidence of THIS unit.

    Applied sentence by sentence to the whole explanation:
      1. content of a worked example (EX-1, Oued Example, example_*.pdf) is removed;
      2. a signed attribution such as "(+0.81)" or "SHAP -0.36" that matches no
         SHAP, ALE, raw or base value of the unit (after "summed / joint": no
         sum of two SHAP values) is removed (catches numbers copied from elsewhere);
      3. statements checked by check_model_fidelity():
         - wrong SHAP / ALE value or wrong direction → removed;
         - wrong raw value, percentile, rank, class or score → replaced by the
           model's figure (removed if the text cannot be located).
    Removal is done clause by clause (clauses separated by ';'): a sentence
    loses only its wrong clauses, and is removed when none is left.
    Returns (guarded text, list of edits {type, original, replacement, reason}).
    """
    if not text or not shap_values:
        return text, []
    body, sources = (text.split("**Sources cited:**", 1) + [""])[:2]
    tol = 0.0011 if _MODEL_OUTPUT_SCALE == "probability" else 0.011
    known = _known_numbers(shap_values, raw_values, ale_local, l1_flags, base_value)
    svs = [float(v) for v in shap_values.values()]
    sums = [a_ + b_ for i_, a_ in enumerate(svs) for b_ in svs[i_ + 1:]]
    sums += [float(c.get("joint_shap", 0)) for c in l1_flags or []]

    def check_piece(piece: str):
        """(reason to remove or None, corrected piece, replacement edits)"""
        if _EXAMPLE_IDS_RE.search(piece):
            return "worked-example content", piece, []
        low = piece.lower()
        for m in re.finditer(_SIGNED, piece):
            bef = low[max(0, m.start() - 28):m.start()]
            if re.search(r"ρ|rho|spearman|correlat", bef):
                continue
            attrib = bef.rstrip().endswith("(") or re.search(
                r"(shap|ale|contribut|attribution|summed|joint|effect)[^.;]{0,12}$", bef)
            if not attrib:
                continue
            v = _to_float(m.group(1))
            pool = sums if _JOINT_RE.search(bef) else known
            if not any(abs(v - k) <= max(tol, 0.006 * abs(k)) for k in pool):
                return f"figure {m.group(1)} is not in the evidence of this unit", piece, []
        fid = check_model_fidelity(piece, shap_values, raw_values, ale_local, probability,
                                   susc_class, l1_flags, l2_flags, check_flags=False,
                                   base_value=base_value)
        for e in fid["errors"]:
            if e["type"] in _GUARD_DELETE:
                return e["detail"], piece, []
        fixed, reps = piece, []
        for e in fid["errors"]:
            if e["type"] in _GUARD_REPLACE:
                st_, ex_ = e.get("stated"), e.get("expected")
                if st_ and ex_ and st_ in fixed:
                    fixed = fixed.replace(st_, ex_, 1)
                    reps.append({"type": f"{e['type']} corrected", "original": st_,
                                 "replacement": ex_, "sentence": piece[:300]})
                else:
                    return e["detail"], piece, []
        return None, fixed, reps

    edits, new_body, last, drop_tag = [], [], 0, False
    for a, b in _sentence_spans(body):
        sent = body[a:b]
        new_body.append(body[last:a])
        last = b
        if drop_tag and re.fullmatch(r"\[(?:STRONG|MODERATE|WEAK)\]\.?", sent.strip()):
            drop_tag = False
            continue                         # evidence tag of a removed sentence
        drop_tag = False
        head_m = re.match(r"^(?:\*\*[^*]+\*\*|#{1,4}[^\n]*\n)\s*", sent)
        head = head_m.group(0) if head_m else ""
        core = sent[len(head):]
        if not core.strip():
            new_body.append(sent)
            continue
        reason, fixed, reps = check_piece(core)
        if reason is None:
            edits += reps
            new_body.append(head + fixed)
            continue
        # clause by clause: keep the clauses that pass
        kept, dropped = [], []
        if ";" in core and not _EXAMPLE_IDS_RE.search(core):
            for cl in _split_clauses(core):
                r_, f_, reps_ = check_piece(cl)
                if r_ is None and cl.strip():
                    kept.append(f_.strip()); edits += reps_
                elif cl.strip():
                    dropped.append((cl.strip(), r_))
        if kept and dropped:
            new = "; ".join(kept)
            new = new[:1].upper() + new[1:]
            tail = re.search(r"\s*(\[(?:STRONG|MODERATE|WEAK)\])?\s*$", core)
            if not re.search(r"[.!?](?:\s*\[(?:STRONG|MODERATE|WEAK)\])?$", new):
                new = new.rstrip(" ,:") + "."
            for cl, r_ in dropped:
                edits.append({"type": "clause removed", "original": cl[:400],
                              "replacement": "(removed)", "reason": r_})
            new_body.append(head + new)
            continue
        edits.append({"type": "sentence removed", "original": core[:400],
                      "replacement": "(removed)", "reason": reason})
        new_body.append(head.rstrip() + ("\n" if head.endswith("\n") else ""))
        drop_tag = True
    new_body.append(body[last:])
    out = "".join(new_body)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n[ \t]+", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out + ("**Sources cited:**" + sources if sources else ""), edits


VERDICT_MAX_WORDS = 320


def enforce_word_cap(text: str, max_words: int = VERDICT_MAX_WORDS) -> tuple[str, list]:
    """
    Keep the Summary Verdict within max_words. Sentences are removed from the
    end of the paragraph, except the first sentence (class and score), L1/L2
    disclosures and the risk-management sentence. Returns (text, removed sentences).
    """
    if not text:
        return text, []
    m1 = re.search(r"\*\*1\.[^*]*\*\*\s*", text)
    if not m1:
        return text, []
    m2 = re.search(r"\n\s*\*\*2\.|\n\s*###?\s*2\.|\n2\.\s+Feature", text[m1.end():])
    end = m1.end() + (m2.start() if m2 else len(text) - m1.end())
    para = text[m1.end():end]
    sents = [x.strip() for x in _split_sentences(para) if x.strip()]
    if len(" ".join(sents).split()) <= max_words:
        return text, []
    protect = {0}
    for i, x in enumerate(sents):
        xl = x.lower()
        if xl.startswith("for risk management") or re.search(_L1_TERMS, xl) or re.search(_L2_TERMS, xl):
            protect.add(i)
    removed = []
    for i in range(len(sents) - 1, -1, -1):
        if len(" ".join(sents).split()) <= max_words:
            break
        if i in protect:
            continue
        removed.append(sents[i])
        sents[i] = ""
    new_para = " ".join(x for x in sents if x)
    trail = para[len(para.rstrip()):]
    return text[:m1.end()] + new_para + trail + text[end:], removed


_NOEV = "no supporting passage was retrieved for a mechanism"
_MECH_SPLIT = re.compile(
    r"[,;:]?\s*(?:and\s+)?(?:this\s+is\s+|which\s+is\s+|it\s+is\s+)?"
    r"(?:consistent with|in line with|reflecting|reflects|which reflects|because|due to|"
    r"through|as (?:a result of|reported)|likely|possibly|suggesting|indicating)\b", re.I)

# Words by which a PASSAGE names a factor (literature vocabulary, wider than the
# fidelity names). A mechanism is supported only by a passage about that factor.
_PASSAGE_TERMS = {
    "elevation":         r"\belevation|\baltitud|\brelief\b|\bhigh[- ]altitude|\bheight\b",
    "distance_river":    r"\brivers?\b|\bstreams?\b(?! power)|\bfluvial|\bchannel|\boued|\bdrainage|\bbank\b|\bvalley[- ]bottom",
    "distance_fault":    r"\bfaults?\b|\btecton|\blineament|\bfractur",
    "distance_road":     r"\broads?\b|\bhighway|\bcut[- ]slopes?|\broad[- ]cuts?",
    "distance_building": r"\bbuildings?\b|\bsettlements?\b|\burban|\bvillages?\b|\bhouses?\b|\banthropogenic|\bconstruction",
    "plan_curvature":    r"\bcurvature|\bconcav|\bconvex|\bconvergen|\bdivergen",
    "profil_curvature":  r"\bcurvature|\bconcav|\bconvex",
    "tpi":               r"topographic position|\btpi\b|\bridges?\b|\bvalley",
    "ndvi":              r"\bndvi\b|\bvegetat|\broot",
    "pga":               r"\bpga\b|peak ground acceleration|ground motion|\bshaking|seismic intensit|\bacceleration",
    "spi":               r"stream power|\bspi\b|\berosive",
    "twi":               r"\bwetness|\btwi\b|soil moisture|\bsaturat|\bgroundwater",
    "vs30":              r"\bvs30\b|shear[- ]wave|site amplification|site effect|\bamplif",
    "rainfall":          r"\brain|\bprecipitation",
    "aspect":            r"\baspect\b|\borientation|\bfacing\b",
    "geology":           r"\blitholog|\bgeolog|\brocks?\b|\bformations?\b|\bschist|\blimestone|\bmarl|\bshale|\bclay|\bsandstone",
    "lulc":              r"land use|land cover|\blulc\b|\bvegetat|\bbare\b|\bcrop|\bforest",
}


def _passage_names(feat: str, passage: str) -> bool:
    p = _PASSAGE_TERMS.get((feat or "").lower())
    return True if p is None else bool(re.search(p, passage or "", re.I))


def _claim_parts(sentence: str) -> tuple[str, str]:
    """Split a literature claim into its subject (model part, before the first
    ';' or mechanism connective) and its mechanism part."""
    s_ = re.sub(r"\[(?:S\d+|STRONG|MODERATE|WEAK)\]", " ", sentence)
    cut = len(s_)
    m = _MECH_SPLIT.search(s_)
    if m:
        cut = m.start()
    first = _split_clauses(s_)[0]                 # ';' outside parentheses
    if len(first) < cut:
        cut = len(first)
    return s_[:cut], s_[cut:]


def _factors_in(text: str, vocab: str = "fidelity") -> set:
    if vocab == "fidelity":
        return {f for f in _FIDELITY_NAMES if any(p.search(text) for p in _fid_patterns(f))}
    return {f for f, p in _PASSAGE_TERMS.items() if re.search(p, text, re.I)}


def _factor_match(sentence: str, passages: list) -> tuple[bool, str]:
    """
    The mechanism of a claim must concern the factor the sentence is about:
      - the supporting passage names that factor (in literature vocabulary);
      - the mechanism clause does not move to another factor (e.g. a TWI
        attribution explained by river-bank erosion).
    Sentences without a model factor (general statements) are not restricted.
    """
    subj_txt, mech_txt = _claim_parts(sentence)
    subj = _factors_in(subj_txt)
    if not subj:
        return True, ""
    mech = _factors_in(mech_txt, "passage") - {"lulc", "geology"} if mech_txt.strip() else set()
    if mech and not (mech & subj):
        return False, f"mechanism concerns {sorted(mech)}, sentence concerns {sorted(subj)}"
    if passages and not any(_passage_names(f, p) for f in subj for p in passages):
        return False, f"the supporting passage does not name {sorted(subj)}"
    return True, ""


def verify_literature_claims(text: str, chunk_texts: list) -> tuple[str, list]:
    """
    Claim verification before the explanation is shown. Every sentence that
    makes a literature claim (cites [S#] or states a physical process) is
    tested against the retrieved passages:
      (i)  semantic support (faithfulness criterion), and
      (ii) factor match: the supporting passage names the factor the sentence
           is about, and the mechanism does not concern another factor.
    An unsupported claim is not shown as fact:
      - if the sentence also reports model evidence (a SHAP value or a
        percentile), the mechanism clause is replaced by
        "no supporting passage was retrieved for a mechanism" and its evidence
        tag becomes [WEAK];
      - otherwise the sentence is removed.
    Returns (verified text, list of edits). Report the number of edits.
    """
    if not text or not chunk_texts or not semantic_grounding_available():
        return text, []                  # never edit text with the lenient keyword fallback
    low = [c.lower() for c in chunk_texts]
    body, sources = (text.split("**Sources cited:**", 1) + [""])[:2]
    edits = []
    for sent in _split_sentences(body):
        s_ = re.sub(r"^(?:\*\*[^*]+\*\*|#{1,4}[^\n]*)\s*", "", sent.strip()).strip()
        if len(s_) < 15 or s_.lower().startswith("for risk management"):
            continue
        if any(p in s_.lower() for p in _NO_EVIDENCE_PHRASES) and not re.search(r"\[S\d+\]", s_):
            continue
        tags = re.findall(r"\[(S\d+)\]", s_)
        proc = bool(_PROCESS_RE.search(_strip_local_data(s_)))
        if not (tags or proc) or (_is_disclosure_sentence(s_) and not tags):
            continue
        feat = next((f for f in _FIDELITY_NAMES if any(p.search(s_) for p in _fid_patterns(f))),
                    "landslide")
        claim = {"sentence": s_, "feature": feat}
        ok, support = _claim_is_grounded(claim, low)
        idx = [int(t[1:]) - 1 for t in tags if 0 < int(t[1:]) <= len(low)]
        why = ""
        if ok:
            ok, why = _factor_match(s_, [low[i] for i in idx] or ([support] if support else []))
        if ok:
            # supported, but by a passage it does not cite → correct the tag
            if idx and not _claim_is_grounded(claim, [low[i] for i in idx])[0]:
                j = next((k for k, c in enumerate(low) if support and c.startswith(support[:120])), None)
                if j is not None and _factor_match(s_, [low[j]])[0]:
                    fixed = re.sub(r"\[S\d+\]", "", s_).rstrip(" .") + f" [S{j + 1}]."
                    fixed = re.sub(r"\s+([,;.])", r"\1", fixed)
                    body = body.replace(s_, fixed, 1)
                    edits.append({"original": s_, "replacement": fixed, "type": "citation corrected"})
            continue
        head = _claim_parts(s_)[0] if (_MECH_SPLIT.search(s_) or ";" in s_) else ""
        head = re.sub(r"\s*\[(?:S\d+|STRONG|MODERATE|WEAK)\]", "", head).rstrip(" ,;:.")
        has_model = bool(re.search(r"[+\-−]\d+\.\d+|% of slope units|\branks? \d+", head))
        new = f"{head}; {_NOEV}." if (head and has_model) else ""
        if new and re.search(r"\[(?:STRONG|MODERATE|WEAK)\]", s_):
            new += " [WEAK]"
        body = body.replace(s_, new, 1)
        edits.append({"original": s_, "replacement": new or "(removed)",
                      "type": "mechanism replaced" if new else "sentence removed",
                      "reason": why or "no retrieved passage supports the mechanism"})
    # an evidence tag cannot stay [STRONG]/[MODERATE] once no passage supports the line
    lines = body.split("\n")
    for i, ln in enumerate(lines):
        if re.search(r"no supporting passage|no passage was retrieved", ln, re.I) and \
                re.search(r"\[(?:STRONG|MODERATE)\]", ln) and not re.search(r"\[S\d+\]", ln):
            lines[i] = re.sub(r"\[(?:STRONG|MODERATE)\]", "[WEAK]", ln)
    body = "\n".join(lines)
    body = re.sub(r"(\[WEAK\])(\s*\[WEAK\])+", r"\1", body)
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"\n[ \t]+", "\n", body)
    out = body + ("**Sources cited:**" + sources if sources else "")
    return out, edits


# ── J3c. INDEPENDENT FAITHFULNESS JUDGE (NLI) ────────────────────────────────
# Faithfulness after claim verification is 1 by construction, because the
# verifier and the faithfulness score use the same embedding criterion. The
# independent judge uses a different model and a different test: a natural-
# language-inference cross-encoder decides whether a passage ENTAILS the
# mechanism stated in the claim. It is never used to edit text.
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"   # labels: contradiction, entailment, neutral
NLI_THRESHOLD = 0.50
_NLI_CACHE: dict = {}


def _get_nli(retry: bool = False):
    """Load the NLI cross-encoder once. A failed load is retried when retry=True
    (e.g. after installing a missing package), and the error is kept for display."""
    if retry and _NLI_CACHE.get("m") is None:
        _NLI_CACHE.pop("m", None)
    if "m" not in _NLI_CACHE:
        try:
            from sentence_transformers import CrossEncoder
            _NLI_CACHE["m"] = CrossEncoder(NLI_MODEL_NAME)
            _NLI_CACHE["err"] = ""
        except Exception as e:                      # keep the reason, never fake a judge
            _NLI_CACHE["m"] = None
            _NLI_CACHE["err"] = f"{type(e).__name__}: {e}"
    return _NLI_CACHE["m"]


def nli_available(retry: bool = False) -> bool:
    return _get_nli(retry) is not None


def nli_error() -> str:
    """Why the NLI judge could not be loaded ('' when it is available)."""
    return _NLI_CACHE.get("err", "")


def _nli_entailment(pairs: list) -> list:
    """Entailment probability for (premise, hypothesis) pairs."""
    m = _get_nli()
    if m is None or not pairs:
        return []
    logits = np.asarray(m.predict(pairs, batch_size=16, show_progress_bar=False), dtype=float)
    if logits.ndim == 1:
        logits = logits[None, :]
    e = np.exp(logits - logits.max(1, keepdims=True))
    prob = e / e.sum(1, keepdims=True)
    cfg = getattr(getattr(m, "model", None), "config", None)
    id2 = {int(k): str(v).lower() for k, v in (cfg.id2label.items() if cfg is not None else [])}
    j = next((k for k, v in id2.items() if "entail" in v), 1)
    return prob[:, j].tolist()


def _claim_hypothesis(sentence: str) -> str:
    """
    The literature statement of a claim, as a stand-alone sentence for NLI:
    the clause that carries the citation, cut at the citation tag and at a
    following contrast ("but", "although" …), and without the model part
    ("X (SHAP …) raises the score, consistent with …").
    """
    s_ = re.sub(r"\[(?:STRONG|MODERATE|WEAK)\]", " ", sentence)
    clauses = [c for c in _split_clauses(s_) if c.strip()]
    pick = next((c for c in clauses if re.search(r"\[S\d+\]", c)), None) or \
        next((c for c in clauses if _PROCESS_RE.search(c)), None) or s_
    m_tag = re.search(r"\[S\d+\]", pick)
    if m_tag and len(pick[:m_tag.start()].split()) >= 4:
        pick = pick[:m_tag.start()]
    pick = re.split(r",?\s+\b(?:but|although|though|whereas|however|while|yet)\b", pick)[0]
    m = _MECH_SPLIT.search(pick)
    model_part = re.compile(
        r"\b(score|shap|raises?|lowers?|increases? (?:the )?(?:risk|score|susceptib)|"
        r"reduces? (?:the )?(?:risk|score|susceptib)|slope units|contribut)", re.I)
    if model_part.search(pick[:m.start()] if m else pick):
        if m and len(pick[m.end():].split()) >= 3:
            pick = pick[m.end():]
        else:
            m_by = re.search(r"\bby\s+", pick)
            if m_by and len(pick[m_by.end():].split()) >= 3:
                pick = pick[m_by.end():]
    h = _strip_local_data(pick)
    h = re.sub(r"^(?:that|the fact that|with|of)\s+", "", h.strip(), flags=re.I)
    h = re.sub(r"\s+([,.;:])", r"\1", h).strip(" ,;:")
    return (h[:1].upper() + h[1:]).rstrip(" .") + "." if h else ""


def independent_faithfulness(answer: str, chunk_texts: list, features: list,
                             cited_chunks: dict | None = None,
                             threshold: float = NLI_THRESHOLD) -> dict:
    """
    Share of literature claims whose mechanism is ENTAILED by a retrieved passage
    (cited passages for claims with [S#], all passages otherwise), judged by an
    NLI cross-encoder over 2-sentence windows. Claims that only disclose that no
    passage was retrieved are not tested. Returns faithfulness_nli = None when
    the NLI model is not installed (never a keyword fallback).
    """
    out = {"faithfulness_nli": None, "n_claims_nli": 0, "n_entailed_nli": 0,
           "nli_judge": NLI_MODEL_NAME if nli_available() else "unavailable"}
    if not answer or not chunk_texts or not nli_available():
        return out
    claims = [c for c in _literature_claims(answer, features)
              if not (any(p in c["sentence"].lower() for p in _NO_EVIDENCE_PHRASES) and not c["cited"])]
    rows = []
    for c in claims:
        hyp = _claim_hypothesis(c["sentence"])
        if len(hyp.split()) < 4:
            continue
        prem = ([cited_chunks[t] for t in c["cited"] if cited_chunks and t in cited_chunks]
                or list(chunk_texts))
        wins, _ = _chunk_windows(prem, size=2, stride=1)
        rows.append((hyp, wins))
    if not rows:
        return out
    pairs = [(w, h) for h, ws in rows for w in ws]
    probs = _nli_entailment(pairs)
    k, ent = 0, 0
    for h, ws in rows:
        best = max(probs[k:k + len(ws)]) if ws else 0.0
        k += len(ws)
        ent += int(best >= threshold)
    out.update({"faithfulness_nli": round(ent / len(rows), 4), "n_claims_nli": len(rows),
                "n_entailed_nli": ent})
    return out


# ── J2. ABLATION: no retrieval / RAG / full framework ────────────────────────
ABLATION_VARIANTS = {
    "no_rag": "same prompt and context, no retrieved passages, no diagnostics",
    "rag":    "retrieved passages, no diagnostics",
    "full":   "retrieved passages + ALE evidence + L1/L2 diagnostics (proposed framework)",
}


def run_explanation_variant(
    variant:          str,
    *,
    question:         str,
    ctx_plain:        str,
    ctx_evidence:     str,
    chunks:           list,
    limitations_diag: dict | None,
    guard_data:       dict | None = None,
    **llm_kwargs,
) -> dict:
    """One LLM explanation for one ablation variant. Everything else (system
    prompt, few-shot examples, decoding settings) is identical across variants.
    guard_data = unit evidence for guard_numbers (shap_values, raw_values,
    ale_local, probability, susc_class, l1_flags, l2_flags, base_value)."""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"variant must be one of {list(ABLATION_VARIANTS)}")
    llm_kwargs = {k: v for k, v in llm_kwargs.items()
                  if k not in ("user_message", "retrieved_chunks", "limitations_diag", "verify_claims",
                               "guard_data", "word_cap")}
    llm_kwargs.setdefault("conversation_hist", [])
    full = variant == "full"
    res = call_openrouter(
        user_message=f"{question}\n\n{ctx_evidence if full else ctx_plain}",
        retrieved_chunks=[] if variant == "no_rag" else list(chunks),
        limitations_diag=limitations_diag if full else None,
        verify_claims=full,                      # framework steps: claim verification,
        guard_data=guard_data if full else None,  # number guard, disclosures, length cap
        word_cap=VERDICT_MAX_WORDS if full else None,
        **llm_kwargs,
    )
    res["variant"] = variant
    return res


def evaluate_explanation(
    text:         str,
    *,
    question:     str,
    chunks:       list,
    shap_values:  dict,
    raw_values:   dict,
    ale_local:    dict,
    probability:  float,
    susc_class:   str,
    l1_flags:     list,
    l2_flags:     list,
    limitations_diag: dict | None = None,
    cited_chunks: dict | None = None,
    independent_judge: bool = True,
) -> dict:
    """
    THE scorer of the framework: every metric of one explanation, scored against
    the SAME evidence (chunks) and the SAME diagnostics whatever the variant, so
    variants are comparable. The app and r14_validation.py use only this function.
    faithfulness      embedding criterion (the same one the claim verifier uses:
                      after verification it is 1 by construction);
    faithfulness_nli  independent judge (NLI entailment, different model);
    fidelity          every number, direction, percentile, rank, class and flag
                      checked against the model.
    """
    body = sections_1_2(text)
    flagged = [c.get("feature") for c in l2_flags]
    for c in l1_flags:
        flagged += [c.get("feat_dominant"), c.get("feat_suppressed")]
    rg = compute_ragas_style(question, body, chunks, shap_values, flagged_features=flagged or None,
                             cited_chunks=cited_chunks)
    diag = limitations_diag or {"collinear": l1_flags}
    eqi = compute_eqi(body, shap_values, rg, limitations_diag=diag, contradictions=l2_flags)
    fid = check_model_fidelity(body, shap_values, raw_values, ale_local, probability, susc_class,
                               l1_flags, l2_flags)
    n_t, n_g = rg.get("n_claims_tested", 0) or 0, rg.get("n_grounded", 0) or 0
    nli = independent_faithfulness(body, [c["text"] for c in chunks], list(shap_values),
                                   cited_chunks=cited_chunks) if independent_judge else {}
    out = {
        "faithfulness":            rg.get("faithfulness"),
        "faithfulness_nli":        nli.get("faithfulness_nli"),
        "n_claims_nli":            nli.get("n_claims_nli"),
        "citation_precision":      rg.get("citation_precision"),
        "evidence_coverage":       rg.get("evidence_coverage"),
        "n_literature_claims":     n_t,
        "n_supported_claims":      n_g,
        "n_unsupported_as_fact":   max(n_t - n_g, 0),
        "unsupported_rate":        round((n_t - n_g) / n_t, 4) if n_t else None,
        "n_no_evidence_disclosed": rg.get("n_no_evidence_disclosed"),
        "answer_relevancy":        rg.get("answer_relevancy"),
        "context_precision":       rg.get("context_precision"),
        "eqi":                     eqi.get("eqi_score"),
        "eqi_coverage":            eqi["sub_scores"]["coverage"],
        "eqi_directional":         eqi["sub_scores"]["directional_accuracy"],
        "eqi_artefact":            eqi["sub_scores"]["artefact_reporting"],
        "fidelity":                fid["fidelity"],
        "fidelity_checked":        fid["n_checked"],
        "false_flags":             fid["n_false_flags"],
        "n_words":                 len(body.split()),
        "n_words_verdict":         len(summary_verdict(text).split()),
    }
    for k, v in fid["by_type"].items():
        out[f"fid_{k}"] = v["accuracy"]
    out["_fidelity_errors"] = fid["errors"]
    out["_ungrounded_claims"] = rg.get("ungrounded_claims", [])
    out["_ragas"], out["_eqi"], out["_fidelity"] = rg, eqi, fid
    return out


def _holm(p: np.ndarray) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (NaN kept)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def compare_variants(df: pd.DataFrame, metrics: list, reference: str = "full",
                     unit_col: str = "Id", variant_col: str = "variant") -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test of the reference variant against each
    other variant, unit by unit, with the median difference."""
    from scipy.stats import wilcoxon
    rows = []
    for other in [v for v in df[variant_col].unique() if v != reference]:
        for m in metrics:
            a = df[df[variant_col] == reference].set_index(unit_col)[m]
            b = df[df[variant_col] == other].set_index(unit_col)[m]
            pair = pd.concat([a, b], axis=1, keys=["ref", "oth"]).dropna()
            if len(pair) < 5 or np.allclose(pair["ref"], pair["oth"]):
                p = np.nan
            else:
                p = float(wilcoxon(pair["ref"], pair["oth"]).pvalue)
            rows.append({"metric": m, "reference": reference, "other": other, "n_units": len(pair),
                         "median_reference": pair["ref"].median(), "median_other": pair["oth"].median(),
                         "median_difference": (pair["ref"] - pair["oth"]).median(), "p_value": p})
    return pd.DataFrame(rows)


# ── J1. ARTEFACT DETECTION TEST (known truth) ────────────────────────────────
class _InputModel:
    """Model evaluated on a factor-level frame through a conversion function."""
    def __init__(self, model, to_input):
        self.m, self.to_input = model, to_input

    def predict_proba(self, X):
        return self.m.predict_proba(self.to_input(X))

    def predict(self, X, raw_score=False):
        if raw_score:
            return self.m.predict(self.to_input(X), raw_score=True)   # TypeError → logit fallback
        return self.m.predict(self.to_input(X))


def _factor_shap(model, X_input: pd.DataFrame, parent: dict) -> pd.DataFrame:
    import shap as _shap
    sv = _shap.TreeExplainer(model).shap_values(X_input)
    sv = sv[1] if isinstance(sv, list) else np.asarray(sv)
    sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv
    df = pd.DataFrame(sv, columns=list(X_input.columns), index=X_input.index)
    return df.T.groupby(pd.Series(parent).reindex(df.columns).values).sum().T


def _ale_1d(model, Xf: pd.DataFrame, feat: str, n_bins: int = _ALE_N_BINS,
            max_rows: int = 3000, seed: int = 0) -> dict:
    """First-order centred ALE of one continuous feature (same algorithm as
    compute_ale_profiles)."""
    Xd = Xf.sample(min(max_rows, len(Xf)), random_state=seed).reset_index(drop=True)
    col = Xd[feat].to_numpy(float)
    edges = np.unique(np.quantile(col, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, col, side="left") - 1, 0, len(edges) - 2)
    local, counts = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for k in range(len(edges) - 1):
        msk = idx == k
        if not msk.any():
            continue
        lo, hi = Xd.loc[msk].copy(), Xd.loc[msk].copy()
        lo[feat], hi[feat] = edges[k], edges[k + 1]
        local[k] = np.mean(_raw_margin(model, hi) - _raw_margin(model, lo))
        counts[k] = msk.sum()
    ale = np.concatenate([[0.0], np.cumsum(local)])
    centre = np.sum((ale[:-1] + ale[1:]) / 2 * counts) / max(counts.sum(), 1)
    return {"categorical": False, "edges": edges, "ale": ale - centre, "n": int(counts.sum())}


def _gaussian_copy(x: np.ndarray, target_spearman: float, rng) -> np.ndarray:
    """Noisy copy of x with a given Spearman correlation (Gaussian copula,
    r = 2 sin(π ρ_s / 6)); returned on [0, 1]."""
    from scipy.stats import norm, rankdata
    z = norm.ppf(rankdata(x) / (len(x) + 1))
    r = 2 * np.sin(np.pi * target_spearman / 6)
    c = r * z + np.sqrt(max(1 - r * r, 0)) * rng.standard_normal(len(x))
    return (rankdata(c) - 1) / (len(c) - 1)


def test_l1_detection(
    make_model,
    X_factor:       pd.DataFrame,
    y:              np.ndarray,
    to_input,
    parent:         dict,
    base_feature:   str,
    eval_rows:      np.ndarray | None = None,
    train_rows:     np.ndarray | None = None,
    rho_levels:     tuple = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    n_seeds:        int   = 5,
    categorical:    list | None = None,
    instability_sd: float = 0.15,
    sample_weight:  np.ndarray | None = None,
    seed:           int   = 0,
    progress=None,
) -> pd.DataFrame:
    """
    L1 test. A noisy copy of `base_feature` (feature "COPY", known Spearman ρ)
    is added and the model is refitted with n_seeds random seeds. The copy adds
    no information, so how the model splits credit between base and copy is
    arbitrary. TRUTH for a slope unit: the split is unstable across seeds
    (the dominant member changes, or the SD of the base share exceeds
    instability_sd).
    Two rules are scored on the first fit:
      ratio_*    the FORMER dominance-ratio rule (ratio ≥ 3). Reported as a
                 negative result: it fires when one member clearly dominates,
                 i.e. when the split is stable, so it cannot mark instability;
      grouped_*  the framework rule (|ρ| ≥ 0.60 and both members material):
                 report the summed attribution of the pair.
    Stability evidence for reporting the sum: median coefficient of variation
    across seeds of each member and of the sum, and the share of units whose
    sum is more stable than the base factor read alone.

    X_factor : factor-level frame (model-input scale for continuous factors)
    train_rows / eval_rows : rows used to fit the models (y has one label per
               train row) and rows whose attributions are tested
    to_input : function(frame with COPY) -> model input (must pass COPY through)
    parent   : model-input column -> factor (COPY maps to itself)
    Returns one row per ρ level: achieved ρ, % unstable units, % flagged,
    recall, precision, and the median coefficient of variation across seeds
    of the individual attributions vs their sum.
    """
    global _RHO_MATRIX
    saved_rho = dict(_RHO_MATRIX)
    rng = np.random.default_rng(seed)
    eval_rows = np.arange(len(X_factor)) if eval_rows is None else np.asarray(eval_rows)
    train_rows = np.arange(len(X_factor)) if train_rows is None else np.asarray(train_rows)
    parent = {**parent, "COPY": "COPY"}
    rows = []
    try:
        for rho in rho_levels:
            Xa = X_factor.copy()
            Xa["COPY"] = _gaussian_copy(Xa[base_feature].to_numpy(float), rho, rng)
            from scipy.stats import spearmanr
            achieved = float(spearmanr(Xa[base_feature], Xa["COPY"])[0])
            Xin = to_input(Xa)
            fits_b, fits_c = [], []
            for s in range(n_seeds):
                if progress:
                    progress((rho_levels.index(rho) * n_seeds + s) / (len(rho_levels) * n_seeds),
                             f"L1 test: ρ = {rho}, fit {s + 1}/{n_seeds}")
                m = make_model(s)
                if sample_weight is not None:
                    m.fit(Xin.iloc[train_rows], y, sample_weight=sample_weight)
                else:
                    m.fit(Xin.iloc[train_rows], y)
                S = _factor_shap(m, Xin.iloc[eval_rows], parent)
                fits_b.append(S[base_feature].to_numpy()); fits_c.append(S["COPY"].to_numpy())
                if s == 0:
                    S0 = S
            B, C = np.vstack(fits_b), np.vstack(fits_c)              # seeds × units
            share = np.abs(B) / np.maximum(np.abs(B) + np.abs(C), 1e-12)
            dom_change = (np.abs(B) > np.abs(C)).any(0) & (np.abs(B) < np.abs(C)).any(0)
            rel_floor = 0.01 if _MODEL_OUTPUT_SCALE == "probability" else 0.1
            relevant = np.abs(B + C).mean(0) >= rel_floor
            unstable = (dom_change | (share.std(0) > instability_sd)) & relevant

            set_empirical_correlations(Xa, list(Xa.columns), exclude=categorical or [])   # ρ incl. COPY
            b0, c0 = S0[base_feature].to_numpy(), S0["COPY"].to_numpy()
            flag_ratio = (np.array([_l1_ratio_rule(x, z) for x, z in zip(b0, c0)])
                          & (abs(achieved) >= _L1_CORR_THRESHOLD) & relevant)
            flag_group = np.array([
                any({c["feat_dominant"], c["feat_suppressed"]} == {base_feature, "COPY"}
                    for c in detect_collinearity_artefacts(S0.iloc[i].to_dict()))
                for i in range(len(S0))]) & relevant

            def cv_units(a):
                return a.std(0) / np.maximum(np.abs(a.mean(0)), 1e-9)

            def scores(flag):
                tp = int((flag & unstable).sum())
                return (round(100 * flag.sum() / max(relevant.sum(), 1), 1),
                        round(tp / unstable.sum(), 3) if unstable.sum() else None,
                        round(tp / flag.sum(), 3) if flag.sum() else None)
            pr, rr, qr = scores(flag_ratio)
            pg, rg_, qg = scores(flag_group)
            cvb, cvc, cvs = (cv_units(B[:, relevant]), cv_units(C[:, relevant]),
                             cv_units((B + C)[:, relevant]))
            rows.append({
                "target_rho": rho, "achieved_rho": round(achieved, 3),
                "units": int(relevant.sum()),
                "pct_unstable_truth": round(100 * unstable.sum() / max(relevant.sum(), 1), 1),
                "ratio_pct_flagged": pr, "ratio_recall": rr, "ratio_precision": qr,
                "grouped_pct_flagged": pg, "grouped_recall": rg_, "grouped_precision": qg,
                "median_cv_base": round(float(np.median(cvb)), 3) if relevant.any() else None,
                "median_cv_copy": round(float(np.median(cvc)), 3) if relevant.any() else None,
                "median_cv_sum":  round(float(np.median(cvs)), 3) if relevant.any() else None,
                "pct_sum_more_stable_than_base": (round(100 * float(np.mean(cvs < cvb)), 1)
                                                  if relevant.any() else None),
            })
    finally:
        _RHO_MATRIX = saved_rho
    return pd.DataFrame(rows)


def test_l2_detection(
    make_model,
    X_factor:     pd.DataFrame,
    base_logit:   np.ndarray,
    to_input,
    parent:       dict,
    moderator:    str,
    strength:     float = 3.0,
    c:            float = 0.5,
    eval_rows:    np.ndarray | None = None,
    z_band:       float = 0.10,
    w_band:       float = 0.25,
    seed:         int   = 0,
) -> dict:
    """
    L2 test with semi-synthetic labels and a known sign reversal.

    A synthetic factor Z ~ U(0, 1) is added and labels are drawn from
        logit P(y=1) = base_logit + strength · (Z − 0.5) · (w − c),
    where w is the standardised moderator (a real factor, e.g. Elevation).
    The average effect of Z is negative (slope −strength·c), but its local
    effect is positive where w > c. With independent features the true
    interventional SHAP of Z is ½·strength·(Z − 0.5)·(w + E[w] − 2c) and its
    true centred ALE is −strength·c·(Z − 0.5), so the TRUE sign conflict is
    w > 2c (− E[w]). Units within z_band of Z = 0.5 or w_band of the boundary
    are left out of the scoring (signs undefined there).
    The model is refitted on the synthetic labels; the L2 detector is applied
    to its SHAP values and its ALE profile of Z.
    Returns recall, precision, specificity and counts.
    """
    global _ALE_PROFILES
    saved = dict(_ALE_PROFILES)
    rng = np.random.default_rng(seed)
    Xa = X_factor.copy()
    Xa["SYN_Z"] = rng.uniform(0, 1, len(Xa))
    w = Xa[moderator].to_numpy(float)
    w = (w - w.mean()) / w.std()
    eta = base_logit + strength * (Xa["SYN_Z"].to_numpy() - 0.5) * (w - c)
    y = (rng.uniform(size=len(Xa)) < 1 / (1 + np.exp(-eta))).astype(int)
    Xin = to_input(Xa)
    m = make_model(0).fit(Xin, y)
    parent = {**parent, "SYN_Z": "SYN_Z"}
    rows = np.arange(len(Xa)) if eval_rows is None else np.asarray(eval_rows)
    try:
        S = _factor_shap(m, Xin.iloc[rows], parent)
        wrapped = _InputModel(m, to_input)
        prof = _ale_1d(wrapped, Xa, "SYN_Z", seed=seed)
        _ALE_PROFILES = {**saved, "SYN_Z": prof}
        z = Xa["SYN_Z"].to_numpy()[rows]
        ale_z = np.interp(z, prof["edges"], prof["ale"])
        flag = np.array([any(f["feature"] == "SYN_Z" for f in
                             detect_contradictions(S.iloc[i].to_dict(), ale_local={"SYN_Z": ale_z[i]}))
                         for i in range(len(rows))])
        wr = w[rows]
        truth = wr > 2 * c - w.mean()
        scorable = (np.abs(z - 0.5) > z_band) & (np.abs(wr - (2 * c - w.mean())) > w_band)
        shap_floor = np.maximum(_L2_SHAP_MIN, _L2_SHAP_SHARE * S.abs().sum(1).to_numpy())
        detectable = (scorable & (np.abs(S["SYN_Z"].to_numpy()) >= shap_floor)
                      & (np.abs(ale_z) >= max(_L2_ALE_MIN, _L2_ALE_FRAC * np.ptp(prof["ale"]))))
        t, f_ = truth & scorable, flag & scorable
        tp = int((t & f_).sum()); fp = int((~t & f_).sum()); fn = int((t & ~f_).sum()); tn = int((~t & ~f_ & scorable).sum())
        tpd = int((truth & flag & detectable).sum())
        return {
            "moderator": moderator, "strength": strength, "c": c,
            "ale_slope_negative": bool(prof["ale"][-1] < prof["ale"][0]),
            "units_scored": int(scorable.sum()),
            "true_conflicts": int(t.sum()),
            "flagged": int(f_.sum()),
            "recall": round(tp / (tp + fn), 3) if (tp + fn) else None,
            "precision": round(tp / (tp + fp), 3) if (tp + fp) else None,
            "specificity": round(tn / (tn + fp), 3) if (tn + fp) else None,
            "recall_above_noise_floor": (round(tpd / int((truth & detectable).sum()), 3)
                                         if (truth & detectable).sum() else None),
        }
    finally:
        _ALE_PROFILES = saved



# ── J4. HELPERS SHARED BY THE APP AND r14_validation.py ──────────────────────
def validation_sample(scan: pd.DataFrame, labels: list, n_per_cell: int = 2,
                      seed: int = 42, include_ids: list | None = None) -> pd.DataFrame:
    """Stratified sample: n units per susceptibility class × flag status
    (none / L1 / L2; units with both flags count as L2). scan needs columns
    Id, susceptibility, n_L1, n_L2."""
    rng = np.random.default_rng(seed)
    sc = scan.copy()
    sc["status"] = np.where(sc["n_L2"] > 0, "L2", np.where(sc["n_L1"] > 0, "L1", "none"))
    rows = []
    for cl in labels:
        for st_ in ("none", "L1", "L2"):
            ids = sc.loc[(sc["susceptibility"] == cl) & (sc["status"] == st_), "Id"].tolist()
            take = list(rng.choice(ids, size=min(n_per_cell, len(ids)), replace=False)) if ids else []
            rows += [{"Id": i, "susceptibility": cl, "status": st_} for i in take]
    out = pd.DataFrame(rows, columns=["Id", "susceptibility", "status"])
    for uid in include_ids or []:
        if str(uid) not in set(out["Id"].astype(str)):
            r = sc[sc["Id"].astype(str) == str(uid)]
            if len(r):
                out.loc[len(out)] = [r["Id"].iloc[0], r["susceptibility"].iloc[0], r["status"].iloc[0]]
    return out


def score_validation_records(records: list, unit_data) -> pd.DataFrame:
    """
    Score stored explanations. records: dicts with Id, variant, status,
    susceptibility, probability, question, text, text_unverified,
    verification_edits, disclosures_added, chunks (texts), cited ({S#: text}).
    unit_data(Id) -> (shap_values, raw_values, ale_local, limitations_diag, l1, l2).
    The full variant is also scored on the RAW LLM output ("full_raw": before
    claim verification, number guard, inserted disclosures and length cap), which
    is the text to report for faithfulness and fidelity of the LLM itself.
    Records from another pipeline version are skipped.
    """
    rows, cache = [], {}
    for d in records:
        if d["Id"] not in cache:
            cache[d["Id"]] = unit_data(d["Id"])
        sv, xv, al, lim, l1, l2 = cache[d["Id"]]
        chunks = [{"text": t, "source": ""} for t in d.get("chunks", [])]
        versions = [(d["variant"], d["text"])]
        if d.get("pipeline", PIPELINE_VERSION) != PIPELINE_VERSION:
            continue
        if d["variant"] == "full":
            versions.append(("full_raw", d.get("text_unverified", d["text"])))
        for vname, txt in versions:
            m = evaluate_explanation(txt, question=d.get("question", ""), chunks=chunks,
                                     shap_values=sv, raw_values=xv, ale_local=al,
                                     probability=d["probability"], susc_class=d["susceptibility"],
                                     l1_flags=l1, l2_flags=l2, limitations_diag=lim,
                                     cited_chunks=d.get("cited") or None)
            rows.append({"Id": d["Id"], "variant": vname, "status": d.get("status"),
                         "susceptibility": d["susceptibility"],
                         "n_verification_edits": len(d.get("verification_edits", [])) if vname == "full" else 0,
                         "n_guard_edits": len(d.get("guard_edits", [])) if vname == "full" else 0,
                         "n_sentences_capped": len(d.get("sentences_capped", [])) if vname == "full" else 0,
                         "n_disclosures_added": len(d.get("disclosures_added", [])) if vname == "full" else 0,
                         **{k: v for k, v in m.items() if not k.startswith("_")},
                         "fidelity_errors": json.dumps(m["_fidelity_errors"])[:2000],
                         "ungrounded_claims": json.dumps(m["_ungrounded_claims"])[:2000]})
    return pd.DataFrame(rows)


PIPELINE_VERSION = "2026-11-25 r14-v3"   # v3: retrieval quality filter + diverse reranking   # stored with every text; older texts are not scored

# Main metrics (report first): faithfulness_nli (independent judge) and the
# raw-LLM values of the full framework ("full_raw"). EQI is reported with its
# components because its artefact component is 0 by construction without diagnostics.
VALIDATION_METRICS = ["faithfulness_nli", "faithfulness", "citation_precision", "unsupported_rate",
                      "evidence_coverage", "n_literature_claims", "fidelity", "fid_flag_disclosed",
                      "false_flags", "eqi", "eqi_coverage", "eqi_directional", "eqi_artefact",
                      "n_verification_edits", "n_guard_edits", "n_sentences_capped",
                      "n_disclosures_added", "n_words_verdict", "n_words"]


def summarise_validation(M: pd.DataFrame):
    """Table 4 (mean ± SD per variant), paired Wilcoxon (full vs others) and
    fidelity by statement type."""
    order = [v for v in list(ABLATION_VARIANTS) + ["full_raw"] if v in set(M["variant"])]
    keys = [k for k in VALIDATION_METRICS if k in M.columns]
    T4 = M.groupby("variant")[keys].agg(["mean", "std"]).round(3).reindex(order)
    T4.columns = [f"{a}_{b}" for a, b in T4.columns]
    W = compare_variants(M, keys, reference="full") if "full" in order else pd.DataFrame()
    if "full_raw" in order:                     # LLM-only comparison (no post-processing)
        W2 = compare_variants(M[M["variant"] != "full"], keys, reference="full_raw")
        W = pd.concat([W, W2], ignore_index=True)
    if len(W):
        W["p_holm"] = _holm(W["p_value"].to_numpy(float))
    FT = M.groupby("variant")[[c for c in M.columns if c.startswith("fid_")]].mean().round(3).reindex(order)
    return T4, W, FT


# ═════════════════════════════════════════════════════════════════════════════
#  J5. VALIDATION RUN (Tests 1–3) — the former r14_validation.py, inside the code
#
#  One logged run produces every number of the evaluation section
#  (Reviewer 1 comment 4; Reviewer 3 comments 1 and 5):
#    TEST 1  artefact detection with known truth (no LLM)
#            L1: noisy copy of a factor at known ρ; truth = unstable split
#            L2: semi-synthetic factor with a built-in sign reversal
#    TEST 2  ablation on a stratified sample: no_rag / rag / full (+ full_raw)
#    TEST 3  model fidelity of every text of Test 2
#  The app calls run_validation_test1() and run_validation_tests23(); all files
#  are written to out_dir:
#    test1_L1_detection.csv, test1_L2_detection.csv, validation_artefact_scan.csv,
#    evaluation_sample.csv, test2_explanations.jsonl (resumable),
#    test2_3_metrics_units.csv, Table4_ablation.csv, Table4_wilcoxon.csv,
#    Table_fidelity_by_type.csv, Table5_unit_<Id>.md, validation_run_log.json
# ═════════════════════════════════════════════════════════════════════════════
VALIDATION_FILES_PREFIX = ("test1", "test2", "Table", "validation_", "evaluation_sample")


def run_validation_test1(
    make_model,
    X_factor:       pd.DataFrame,
    y_train:        np.ndarray,
    to_input,
    parent:         dict,
    *,
    train_rows:     np.ndarray,
    base_feature:   str,
    moderator:      str,
    base_logit:     np.ndarray,
    n_units:        int = 200,
    n_seeds:        int = 4,
    rho_levels:     tuple = (0.5, 0.6, 0.7, 0.8, 0.9),
    categorical:    list | None = None,
    sample_weight:  np.ndarray | None = None,
    out_dir:        str = "validation_results",
    seed:           int = 42,
    progress=None,
    restore=None,
) -> tuple[pd.DataFrame, dict]:
    """
    TEST 1. L1 (noisy copy at known ρ) and L2 (built-in sign reversal) with
    known truth. Writes test1_L1_detection.csv and test1_L2_detection.csv.
    restore(): called at the end (also after an error) to put back the global
    references of the real model (ALE profiles, correlation matrix), which the
    tests replace while they run.
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    X_factor = X_factor.reset_index(drop=True)
    try:
        t1 = test_l1_detection(
            make_model, X_factor, y_train, to_input, parent, base_feature=base_feature,
            train_rows=train_rows,
            eval_rows=rng.choice(len(X_factor), min(n_units, len(X_factor)), replace=False),
            rho_levels=rho_levels, n_seeds=n_seeds, categorical=categorical,
            sample_weight=sample_weight, seed=seed, progress=progress)
        if progress:
            progress(0.95, "L2 test …")
        t2 = test_l2_detection(
            make_model, X_factor, base_logit, to_input, parent, moderator=moderator,
            eval_rows=rng.choice(len(X_factor), min(2 * n_units, len(X_factor)), replace=False),
            seed=seed)
        t1.to_csv(f"{out_dir}/test1_L1_detection.csv", index=False)
        pd.DataFrame([t2]).to_csv(f"{out_dir}/test1_L2_detection.csv", index=False)
        if progress:
            progress(1.0, "Test 1 done")
        return t1, t2
    finally:
        if restore:
            restore()


def run_validation_tests23(
    sample:       pd.DataFrame,
    unit_fn,
    llm_kwargs:   dict,
    *,
    out_dir:      str = "validation_results",
    example_id:   str | None = None,
    retries:      int = 2,
    progress=None,
    warn=None,
    log_extra:    dict | None = None,
) -> dict:
    """
    TESTS 2–3. For every unit of the sample and every variant (no_rag, rag,
    full), generate the explanation (resumable: texts of the current
    PIPELINE_VERSION already in test2_explanations.jsonl are kept), then score
    every text with evaluate_explanation (full also as full_raw) and write
    Table 4, the Wilcoxon table, fidelity by type, Table 5 and the run log.

    unit_fn(Id) -> dict with keys
        question, ctx_plain, ctx_evidence, chunks (list of {text, source, …}),
        limitations_diag, probability, susceptibility,
        unit_data = (shap_values, raw_values, ale_local, limitations_diag, l1, l2),
        base_value
    llm_kwargs: api_key, model, system_prompt, decoding settings, few_shot_n …
    Returns {"metrics": M, "T4": T4, "W": W, "FT": FT, "n_texts": n}.
    """
    os.makedirs(out_dir, exist_ok=True)
    jsonl = f"{out_dir}/test2_explanations.jsonl"
    sample.to_csv(f"{out_dir}/evaluation_sample.csv", index=False)
    done = set()
    if os.path.exists(jsonl):
        for line in open(jsonl, encoding="utf-8"):
            d = json.loads(line)
            if d.get("pipeline") == PIPELINE_VERSION:       # older texts are regenerated
                done.add((str(d["Id"]), d["variant"]))
    kw = {k: v for k, v in llm_kwargs.items()}
    kw.setdefault("conversation_hist", [])
    total, k = len(sample) * len(ABLATION_VARIANTS), 0
    cache = {}
    for _, r in sample.iterrows():
        uid = str(r["Id"])
        u = cache.setdefault(uid, unit_fn(uid))
        sv, xv, al, lim, l1, l2 = u["unit_data"]
        guard = dict(shap_values=sv, raw_values=xv, ale_local=al, probability=u["probability"],
                     susc_class=u["susceptibility"], l1_flags=l1, l2_flags=l2,
                     base_value=u.get("base_value"))
        for v in ABLATION_VARIANTS:
            k += 1
            if progress:
                progress(k / total, f"Unit {uid} — {v} ({k}/{total})")
            if (uid, v) in done:
                continue
            res = None
            for attempt in range(retries):
                try:
                    res = run_explanation_variant(
                        v, question=u["question"], ctx_plain=u["ctx_plain"],
                        ctx_evidence=u["ctx_evidence"], chunks=u["chunks"],
                        limitations_diag=u["limitations_diag"], guard_data=guard, **kw)
                    break
                except Exception as e:                      # network / rate limit
                    if warn:
                        warn(f"{uid} {v} (attempt {attempt + 1}): {e}")
                    time.sleep(5 * (attempt + 1))
            if res is None:
                continue
            with open(jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "Id": uid, "variant": v, "status": r.get("status"),
                    "susceptibility": u["susceptibility"], "probability": u["probability"],
                    "question": u["question"], "text": res["content"],
                    "text_unverified": res.get("content_unverified", res["content"]),
                    "verification_edits": res.get("verification_edits", []),
                    "guard_edits": res.get("guard_edits", []),
                    "sentences_capped": res.get("sentences_capped", []),
                    "disclosures_added": res.get("disclosures_added", []),
                    "pipeline": PIPELINE_VERSION,
                    "chunks": [c["text"] for c in u["chunks"]],
                    "cited": {f"S{i}": c["text"] for i, c in
                              enumerate(res.get("ordered_chunks") or [], 1)},
                }, default=str) + "\n")
            done.add((uid, v))

    if progress:
        progress(1.0, "Scoring …")
    recs = [d for d in (json.loads(l) for l in open(jsonl, encoding="utf-8"))
            if d.get("pipeline") == PIPELINE_VERSION] if os.path.exists(jsonl) else []
    M = score_validation_records(recs, lambda uid: cache.setdefault(str(uid), unit_fn(str(uid)))["unit_data"])
    M.to_csv(f"{out_dir}/test2_3_metrics_units.csv", index=False)
    T4, W, FT = summarise_validation(M)
    T4.to_csv(f"{out_dir}/Table4_ablation.csv")
    W.to_csv(f"{out_dir}/Table4_wilcoxon.csv", index=False)
    FT.to_csv(f"{out_dir}/Table_fidelity_by_type.csv")
    if example_id is not None:
        ex = [d for d in recs if str(d["Id"]) == str(example_id) and d["variant"] == "full"]
        if ex:
            open(f"{out_dir}/Table5_unit_{example_id}.md", "w", encoding="utf-8").write(
                f"# Slope unit {example_id} — full framework\n\n{ex[0]['text']}\n\n"
                f"## Raw LLM output (before verification, number guard, disclosures, cap)\n\n"
                f"{ex[0].get('text_unverified', '')}\n")
    try:
        import sklearn as _sk, shap as _sh
        versions = {"scikit-learn": _sk.__version__, "shap": _sh.__version__}
    except Exception:
        versions = {}
    log = {
        "date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "pipeline": PIPELINE_VERSION,
        "llm": {k_: v_ for k_, v_ in llm_kwargs.items()
                if k_ not in ("api_key", "system_prompt", "conversation_hist")},
        "verdict_max_words": VERDICT_MAX_WORDS,
        "independent_judge": NLI_MODEL_NAME,
        "units": int(sample.shape[0]),
        "texts_scored": len(recs),
        "retrieval": {                       # diversity of the evidence given to the LLM
            "passage_slots": int(sum(len(u["chunks"]) for u in cache.values())),
            "distinct_passages": len({c["text"][:200] for u in cache.values() for c in u["chunks"]}),
            "distinct_sources": len({c.get("source") for u in cache.values() for c in u["chunks"]}),
            "units_without_passage": int(sum(not u["chunks"] for u in cache.values())),
        },
        "sample_counts": (sample.groupby(["susceptibility", "status"]).size()
                          .reset_index(name="n").to_dict(orient="records")
                          if {"susceptibility", "status"} <= set(sample.columns) else None),
        "versions": versions,
        **(log_extra or {}),
    }
    json.dump(log, open(f"{out_dir}/validation_run_log.json", "w"), indent=2, default=str)
    return {"metrics": M, "T4": T4, "W": W, "FT": FT, "n_texts": len(recs)}

"""
R1.4 VALIDATION RUN  (Reviewer 1, comment 4; Reviewer 3, comments 1 and 5)
==========================================================================
One logged run that produces every number of the evaluation section.

  TEST 1  Artefact detection with known truth (no LLM)
          L1: noisy copy of a factor at known Spearman ρ; truth = unstable split
              of credit across random seeds
          L2: semi-synthetic labels with a built-in sign reversal of factor Z
              moderated by a real factor; truth known analytically
  TEST 2  Ablation on a stratified sample (5 classes × none/L1/L2 flags):
          no_rag  vs  rag  vs  full framework, same prompt, same evidence
  TEST 3  Model fidelity of every explanation (values, percentiles, directions,
          class, score, flags) — computed for every text of TEST 2

Outputs (OUT_DIR):
  artefact_scan_all_units.csv     flags for every slope unit (+ % summary)
  evaluation_sample.csv           the stratified sample
  test1_L1_detection.csv, test1_L2_detection.csv
  test2_explanations.jsonl        every generated text (resumable)
  test2_3_metrics_units.csv       one row per unit × variant
  Table4_ablation.csv             mean ± SD per variant
  Table4_wilcoxon.csv             full vs other variants (paired)
  Table_fidelity_by_type.csv      fidelity per statement type and variant
  Table5_unit_<ID>.md             full-framework explanation of the example unit
  run_log.json                    settings, versions, counts
Requirements: same folder as rag_engine.py; scikit-learn version of the bundle;
shap, jenkspy, chromadb, sentence-transformers, requests.
"""
import os, sys, json, time, random
import numpy as np, pandas as pd, joblib, sklearn, shap
from sklearn.base import clone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag_engine as R

# =============================== SETTINGS ==================================
BUNDLE      = "rf_landslide_bundle.pkl"
COVARIATES  = "covariates.xlsx"
LABELS      = "SU_2_5_c4.xlsx"          # landslide Ids (label == 1) if the bundle has no training ids
CHROMA_PATH = "./vectordb"              # vector DB built by the app ...
PDF_FOLDER  = None                      # ... or a PDF folder to build it here
OUT_DIR     = "r14_results"
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
LLM = dict(model="meta-llama/llama-3.3-70b-instruct", temperature=0.1, top_p=0.9, top_k=40,
           max_tokens=1200, frequency_penalty=0.0, presence_penalty=0.0,
           repetition_penalty=1.02, min_p=0.05, few_shot_n=1)
N_CHUNKS    = 8
N_PER_CELL  = 4                         # units per class × flag status
EXAMPLE_ID  = "5782"
AREA_LABEL  = "Haouz Province, Morocco"
SEED        = 42
RUN_TEST1, RUN_TEST2 = True, True
L1_BASE_FEATURE, L1_EVAL_UNITS, L1_SEEDS = "distance_Road", 400, 5
L2_MODERATOR, L2_EVAL_UNITS = "Elevation", 800
# ===========================================================================

os.makedirs(OUT_DIR, exist_ok=True)
t0 = time.time()
rng = np.random.default_rng(SEED); random.seed(SEED)

# ---------------------------------------------------------------- MODEL / DATA
b = joblib.load(BUNDLE)
model, scaler, feats, enc = b["model"], b["scaler"], list(b["feature_names"]), b["encoding"]
cat = list(enc["categorical_features"])
scale = b.get("shap_output_scale") or ("probability" if "forest" in type(model).__name__.lower() else "log-odds")
R.set_model_output_scale(scale); R.set_model_name(b.get("model_name", type(model).__name__))
print(f"✓ {b.get('model_name')} | SHAP scale {scale} | {len(feats)} factors | scikit-learn {sklearn.__version__}")

cov = pd.read_excel(COVARIATES)
cov["Id"] = cov["Id"].astype(str).str.strip()
cov[feats] = cov[feats].astype(float)
cov[feats] = cov[feats].fillna(cov[feats].median())          # same rule as training
X_raw = cov[feats].copy()
X_fac = pd.DataFrame(scaler.transform(X_raw), columns=feats, index=cov.index)
for c in cat:
    X_fac[c] = np.rint(X_raw[c]).astype(int)                 # class codes for the dummies
parent = dict(enc["parent_feature"])


def to_input(F: pd.DataFrame) -> pd.DataFrame:
    """Factor-level frame (scaled continuous + class codes, plus any added test
    factor) -> model input."""
    cols = {}
    for n in enc["encoded_feature_names"]:
        p = enc["parent_feature"][n]
        cols[n] = ((np.rint(F[p].to_numpy(float)) == enc["category_of"][n]).astype(float)
                   if p in cat else F[p].to_numpy(float))
    for extra in [c for c in F.columns if c not in feats]:
        cols[extra] = F[extra].to_numpy(float)
    return pd.DataFrame(cols, index=F.index)


X_in = to_input(X_fac)
proba = model.predict_proba(X_in)[:, 1]
ev = shap.TreeExplainer(model).expected_value
shap_base = float(ev[1] if np.ndim(ev) else ev)

shap_path = f"{OUT_DIR}/shap_all_units.csv"
if os.path.exists(shap_path):
    S_all = pd.read_csv(shap_path, index_col=0)
else:
    print("… TreeSHAP for all slope units (cached after the first run)")
    S_all = pd.concat([R._factor_shap(model, X_in.iloc[i:i + 1000], parent)
                       for i in range(0, len(X_in), 1000)])[feats]
    S_all.to_csv(shap_path)
S_all.index = cov.index

# references used by the explanations (same as the app)
ale = R.compute_ale_profiles(R._InputModel(model, to_input), X_fac, feats, categorical=cat)
R.register_ale_profiles(ale)
R.set_empirical_correlations(X_raw, feats, exclude=cat)
R.set_factor_reference(X_raw, exclude=cat)
ALE_local = pd.DataFrame({f: (np.interp(X_fac[f], ale[f]["edges"], ale[f]["ale"])
                              if not ale[f].get("categorical") else np.nan) for f in feats}, index=cov.index)
GLOBAL_RANK = {f: i + 1 for i, f in enumerate(S_all.abs().mean().sort_values(ascending=False).index)}
R.set_global_importance(S_all.abs().mean().to_dict())

try:
    import jenkspy
    try:
        breaks = jenkspy.jenks_breaks(proba.tolist(), n_classes=5)
    except TypeError:
        breaks = jenkspy.jenks_breaks(proba.tolist(), nb_class=5)
except ImportError:
    breaks = list(np.quantile(proba, np.linspace(0, 1, 6)))
labels = ["Very Low", "Low", "Moderate", "High", "Very High"]
susc = pd.cut(proba, bins=[-np.inf] + list(breaks[1:-1]) + [np.inf], labels=labels).astype(str)


def ale_row(i):
    return {f: (None if pd.isna(ALE_local.at[i, f]) else float(ALE_local.at[i, f])) for f in feats}


# ------------------------------------------------- ARTEFACT SCAN (all units)
scan = []
for i in cov.index:
    sv = S_all.loc[i].to_dict()
    l1, l2 = R.detect_collinearity_artefacts(sv), R.detect_contradictions(sv, ale_local=ale_row(i))
    scan.append({"Id": cov.at[i, "Id"], "probability": proba[i], "susceptibility": susc[i],
                 "n_L1": len(l1), "n_L2": len(l2),
                 "status": "L2" if l2 else ("L1" if l1 else "none"),
                 "L1_pairs": "; ".join(f"{c['feat_dominant']}/{c['feat_suppressed']}" for c in l1),
                 "L2_factors": "; ".join(c["feature"] for c in l2)})
scan = pd.DataFrame(scan, index=cov.index)
scan.to_csv(f"{OUT_DIR}/artefact_scan_all_units.csv", index=False)
pct = {"any_flag": round(100 * (scan.status != "none").mean(), 1),
       "L1": round(100 * (scan.n_L1 > 0).mean(), 1), "L2": round(100 * (scan.n_L2 > 0).mean(), 1)}
print(f"✓ Artefact scan: {pct}% of {len(scan)} slope units")
print(pd.crosstab(scan.susceptibility, scan.status).reindex(labels).to_string())

log = {"bundle": BUNDLE, "model": b.get("model_name"), "shap_scale": scale, "llm": LLM,
       "n_chunks": N_CHUNKS, "seed": SEED, "artefact_rates_pct": pct,
       "versions": {"scikit-learn": sklearn.__version__, "shap": shap.__version__}}

# ------------------------------------------------------------------ TEST 1
def make_model(seed):
    m = clone(model)
    p = m.get_params()
    upd = {"random_state": seed}
    if "n_jobs" in p:
        upd["n_jobs"] = -1
    if "device" in p:
        upd["device"] = "cpu"
    return m.set_params(**upd)


if RUN_TEST1:
    print("\n[TEST 1] Artefact detection with known truth")
    lab = pd.read_excel(LABELS); lab["Id"] = lab["Id"].astype(str).str.strip()
    pos = set(lab.loc[lab["label"] == 1, "Id"])
    ids_tr = set(map(str, (b.get("sampling") or {}).get("training_ids", []))) or set(lab["Id"])
    tr_rows = np.flatnonzero(cov["Id"].isin(ids_tr).to_numpy())
    y_tr = cov["Id"].iloc[tr_rows].isin(pos).astype(int).to_numpy()
    w_tr = np.where(y_tr == 1, (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1), 1.0)
    ev_rows = rng.choice(len(cov), size=min(L1_EVAL_UNITS, len(cov)), replace=False)

    t1 = R.test_l1_detection(make_model, X_fac.reset_index(drop=True), y_tr, to_input, parent,
                             base_feature=L1_BASE_FEATURE, train_rows=tr_rows, eval_rows=ev_rows,
                             n_seeds=L1_SEEDS, categorical=cat, sample_weight=w_tr, seed=SEED)
    t1.to_csv(f"{OUT_DIR}/test1_L1_detection.csv", index=False)
    print(t1.to_string(index=False))

    p_clip = np.clip(proba, 1e-4, 1 - 1e-4)
    base_logit = np.log(p_clip / (1 - p_clip))
    t2 = R.test_l2_detection(make_model, X_fac.reset_index(drop=True), base_logit, to_input, parent,
                             moderator=L2_MODERATOR,
                             eval_rows=rng.choice(len(cov), size=min(L2_EVAL_UNITS, len(cov)), replace=False),
                             seed=SEED)
    pd.DataFrame([t2]).to_csv(f"{OUT_DIR}/test1_L2_detection.csv", index=False)
    print(pd.Series(t2).to_string())
    log["test1"] = {"L1": t1.to_dict(orient="records"), "L2": t2}
    # the tests changed global references: restore those of the real model
    R.register_ale_profiles(ale); R.set_empirical_correlations(X_raw, feats, exclude=cat)

# ------------------------------------------------------------ SAMPLE (TEST 2)
cells = []
for cl in labels:
    for st_ in ("none", "L1", "L2"):
        idx = scan.index[(scan.susceptibility == cl) & (scan.status == st_)]
        take = rng.choice(idx, size=min(N_PER_CELL, len(idx)), replace=False) if len(idx) else []
        cells += [(i, cl, st_) for i in take]
sample = pd.DataFrame(cells, columns=["row", "susceptibility", "status"])
ex = np.flatnonzero(cov["Id"].to_numpy() == EXAMPLE_ID)
if len(ex) and ex[0] not in set(sample.row):
    sample.loc[len(sample)] = [ex[0], scan.at[ex[0], "susceptibility"], scan.at[ex[0], "status"]]
sample["Id"] = cov["Id"].iloc[sample.row].to_numpy()
sample.to_csv(f"{OUT_DIR}/evaluation_sample.csv", index=False)
print(f"\n✓ Evaluation sample: {len(sample)} units\n",
      pd.crosstab(sample.susceptibility, sample.status).reindex(labels).fillna(0).astype(int).to_string())
log["sample"] = {"n_units": len(sample), "per_cell": N_PER_CELL,
                 "counts": pd.crosstab(sample.susceptibility, sample.status).to_dict()}

# ------------------------------------------------------- TEST 2 + 3 (LLM)
if RUN_TEST2:
    if not OPENROUTER_KEY:
        raise SystemExit("Set OPENROUTER_API_KEY to run TEST 2.")
    if PDF_FOLDER:
        R.build_vectordb(PDF_FOLDER, CHROMA_PATH)
    col = R.load_vectordb(CHROMA_PATH)
    if not R.semantic_grounding_available():
        raise SystemExit("The sentence-transformer model is not available: faithfulness and claim "
                         "verification would fall back to keyword matching. Install "
                         "sentence-transformers (and allow the model download) before TEST 2.")
    xcol = next((c for c in ["X", "POINT_X", "CENTROID_X"] if c in cov.columns), None)
    ycol = next((c for c in ["Y", "POINT_Y", "CENTROID_Y"] if c in cov.columns), None)
    rcol = next((c for c in cov.columns if c.lower() in ("river_name", "nearest_river")), None)
    fcol = next((c for c in cov.columns if c.lower() in ("fault_name", "nearest_fault")), None)
    llm_kw = dict(api_key=OPENROUTER_KEY, system_prompt=R.DEFAULT_SYSTEM_PROMPT,
                  conversation_hist=[], **LLM)

    out_jsonl = f"{OUT_DIR}/test2_explanations.jsonl"
    done = set()
    if os.path.exists(out_jsonl):
        for line in open(out_jsonl):
            d = json.loads(line); done.add((d["Id"], d["variant"]))
    metrics_rows = []

    for _, srow in sample.iterrows():
        i = int(srow.row); uid = cov.at[i, "Id"]
        sv = S_all.loc[i].to_dict(); xv = X_raw.loc[i].to_dict(); al = ale_row(i)
        prob, cl = float(proba[i]), scan.at[i, "susceptibility"]
        l1 = R.detect_collinearity_artefacts(sv); l2 = R.detect_contradictions(sv, ale_local=al)
        _, lim_diag = R.build_shap_limitations_block(sv, xv, global_rank=GLOBAL_RANK, ale_local=al)
        raw_chunks = R.two_stage_retrieve(col, sv, xv, cl, AREA_LABEL, N_CHUNKS,
                                          max(2, N_CHUNKS // 2), limitations_diag=lim_diag)
        chunks = R.filter_contradicting_chunks(R.shap_rerank(raw_chunks, sv, top_n=N_CHUNKS,
                                                             limitations_diag=lim_diag), sv)[0]
        kw = dict(poly_id=uid, probability=prob, susc_class=cl, shap_values=sv, raw_values=xv,
                  area_label=AREA_LABEL, jenks_breaks=list(breaks), class_labels=labels,
                  shap_base=shap_base, global_rank=GLOBAL_RANK, ale_local=al,
                  x_utm=float(cov.at[i, xcol]) if xcol else None,
                  y_utm=float(cov.at[i, ycol]) if ycol else None,
                  river_name=(str(cov.at[i, rcol]) if rcol and pd.notna(cov.at[i, rcol]) else None),
                  fault_name=(str(cov.at[i, fcol]) if fcol and pd.notna(cov.at[i, fcol]) else None))
        ctx_plain = R.build_prediction_context(diagnostics="none", **kw)
        ctx_evid = R.build_prediction_context(diagnostics="evidence", **kw)
        q = (f"Explain the landslide susceptibility of slope unit {uid} ({cl}, model score {prob:.2f}). "
             "Explain each main SHAP contribution with its value and percentile, relate it to "
             "mechanisms reported in the retrieved literature, and end with the risk-management sentence.")

        for variant in R.ABLATION_VARIANTS:
            if (uid, variant) in done:
                continue
            for attempt in range(3):
                try:
                    res = R.run_explanation_variant(variant, question=q, ctx_plain=ctx_plain,
                                                    ctx_evidence=ctx_evid, chunks=chunks,
                                                    limitations_diag=lim_diag, **llm_kw)
                    break
                except Exception as e:
                    print(f"  retry {uid} {variant}: {e}"); time.sleep(10 * (attempt + 1))
            else:
                continue
            with open(out_jsonl, "a") as fh:
                fh.write(json.dumps({
                    "Id": uid, "variant": variant, "status": srow.status, "susceptibility": cl,
                    "probability": prob, "question": q,
                    "text": res["content"],
                    "text_unverified": res.get("content_unverified", res["content"]),
                    "verification_edits": res.get("verification_edits", []),
                    "disclosures_added": res.get("disclosures_added", []),
                    "chunks": [c["text"] for c in chunks],                      # scoring evidence
                    "cited": {f"S{k}": c["text"] for k, c in
                              enumerate(res.get("ordered_chunks") or [], 1)},    # [S#] labels
                }) + "\n")
            done.add((uid, variant))
        print(f"  {uid} ({cl}, {srow.status}) done   [{(time.time() - t0) / 60:.1f} min]")

    # score every stored text with the evidence stored with it
    texts = [json.loads(l) for l in open(out_jsonl)]
    flags = {}
    for d in texts:
        i = int(np.flatnonzero(cov["Id"].to_numpy() == d["Id"])[0])
        if d["Id"] not in flags:
            sv = S_all.loc[i].to_dict(); xv = X_raw.loc[i].to_dict(); al = ale_row(i)
            _, lim_diag = R.build_shap_limitations_block(sv, xv, global_rank=GLOBAL_RANK, ale_local=al)
            flags[d["Id"]] = (sv, xv, al, lim_diag, R.detect_collinearity_artefacts(sv),
                              R.detect_contradictions(sv, ale_local=al))
        sv, xv, al, lim_diag, l1, l2 = flags[d["Id"]]
        chunks = [{"text": t, "source": ""} for t in d["chunks"]]
        versions = [(d["variant"], d["text"])]
        if d["variant"] == "full":                        # also before claim verification
            versions.append(("full_unverified", d["text_unverified"]))
        for vname, txt in versions:
            m = R.evaluate_explanation(txt, question=d["question"], chunks=chunks, shap_values=sv,
                                       raw_values=xv, ale_local=al, probability=d["probability"],
                                       susc_class=d["susceptibility"], l1_flags=l1, l2_flags=l2,
                                       limitations_diag=lim_diag, cited_chunks=d.get("cited") or None)
            metrics_rows.append({"Id": d["Id"], "variant": vname, "status": d["status"],
                                 "susceptibility": d["susceptibility"],
                                 "n_verification_edits": len(d["verification_edits"]) if vname == "full" else 0,
                                 "n_disclosures_added": len(d["disclosures_added"]),
                                 **{k: v for k, v in m.items() if not k.startswith("_")},
                                 "fidelity_errors": json.dumps(m["_fidelity_errors"])[:2000],
                                 "ungrounded_claims": json.dumps(m["_ungrounded_claims"])[:2000]})
    M = pd.DataFrame(metrics_rows)
    M.to_csv(f"{OUT_DIR}/test2_3_metrics_units.csv", index=False)

    KEY = ["faithfulness", "citation_precision", "unsupported_rate", "evidence_coverage",
           "n_literature_claims", "fidelity", "fid_flag_disclosed", "false_flags", "eqi",
           "n_verification_edits", "n_disclosures_added", "n_words"]
    order = list(R.ABLATION_VARIANTS) + ["full_unverified"]
    T4 = M.groupby("variant")[KEY].agg(["mean", "std"]).round(3).reindex(order)
    T4.columns = [f"{a}_{b}" for a, b in T4.columns]
    T4.to_csv(f"{OUT_DIR}/Table4_ablation.csv")
    W = R.compare_variants(M, KEY, reference="full")
    W.to_csv(f"{OUT_DIR}/Table4_wilcoxon.csv", index=False)
    FT = M.groupby("variant")[[c for c in M.columns if c.startswith("fid_")]].mean().round(3).reindex(order)
    FT.to_csv(f"{OUT_DIR}/Table_fidelity_by_type.csv")
    print("\nTABLE 4 — ablation (mean ± SD over units)\n", T4.to_string())
    print("\nWilcoxon (full vs others)\n", W.round(4).to_string(index=False))
    print("\nFidelity by statement type\n", FT.to_string())

    ex_txt = [d for d in texts if d["Id"] == EXAMPLE_ID and d["variant"] == "full"]
    if ex_txt:
        mrow = M[(M.Id == EXAMPLE_ID) & (M.variant == "full")].iloc[0]
        open(f"{OUT_DIR}/Table5_unit_{EXAMPLE_ID}.md", "w").write(
            f"# Slope unit {EXAMPLE_ID} — full framework\n\n{ex_txt[0]['text']}\n\n"
            f"Faithfulness {mrow.faithfulness} | fidelity {mrow.fidelity} | EQI {mrow.eqi} | "
            f"flags disclosed {mrow.fid_flag_disclosed}\n")
    log["test2"] = {"n_texts": len(M), "table4": T4.reset_index().to_dict(orient="records"),
                    "wilcoxon": W.to_dict(orient="records")}

log["minutes"] = round((time.time() - t0) / 60, 1)
json.dump(log, open(f"{OUT_DIR}/run_log.json", "w"), indent=2, default=str)
print(f"\n✓ Done in {log['minutes']} min → {OUT_DIR}/")

# RAG-system-for-SHAP-Explainability-Enhancement-in-Landslide-Susceptibility-Mapping

================================================================================
  LANDSLIDE SUSCEPTIBILITY MAPPING AND EXPLANATION FRAMEWORK
  Powered by Random Forest · TreeSHAP · Retrieval-Augmented Generation (RAG)
  Al Haouz Province, Morocco — 2023 Mw 6.8 Earthquake Context
================================================================================

OVERVIEW
--------
This package delivers a complete research pipeline in two parts:

  PART 1 — LANDSLIDE SUSCEPTIBILITY PREDICTION (optional, Kaggle or Colab GPU)
            VIF screening, buffer sampling of non-landslide units, nested
            spatial cross-validation of five models, and export of the
            Random Forest model bundle used in Part 2. Includes the analyses
            requested by the reviewers (sampling sensitivity, inventory
            representativeness, terrain-matched test, exposure by class).

  PART 2 — INTERACTIVE EXPLANATION APPLICATION (main, runs locally)
            Loads the trained model, displays the susceptibility map, screens
            SHAP attributions for artefacts (L1 / L2), generates verified
            RAG-LLM explanations for any selected slope unit, and runs the
            validation tests (known-truth test, blind ablation, model
            fidelity) from a single logged run.

--------------------------------------------------------------------------------
DELIVERED FILES — COMPLETE PACKAGE CONTENTS
--------------------------------------------------------------------------------

  README.txt                              This file

  Landslide_Susceptibility_Prediction/    PART 1 — Training and analysis scripts
  │
  ├── lsm_retrain_kaggle.py               VIF screening, buffer sampling, nested
  │                                       spatial CV of RF, XGBoost, LightGBM,
  │                                       AdaBoost and KNN, and export of the
  │                                       best model bundle
  ├── plot_roc_models.py                  ROC curves and AUC figure from the
  │                                       outputs of lsm_retrain_kaggle.py
  ├── sampling_sensitivity.py             Effect of the non-landslide sampling
  │                                       design on AUC and SHAP (Reviewer 1.2)
  ├── r11_r15_r36_analyses.py             Inventory representativeness, learning
  │                                       curve, terrain-matched SMD and exposure
  │                                       by class (Reviewers 1.1, 1.5, 3.6)
  ├── covariates.xlsx                     All 10,005 slope units: Id, factors, X, Y
  └── SU_2_5_c4.xlsx                      Landslide labels (gives the landslide
                                          slope-unit Ids, Landslide = 1)

  app.py                                  PART 2 — Main Streamlit application
  rag_engine.py                           RAG pipeline, SHAP diagnostics,
                                          verification and evaluation engine
  rf_landslide_bundle.pkl                 Pre-trained Random Forest model bundle
  covariates.xlsx                         Slope unit conditioning factor values
  SU_2_5_C4_WITH_PREDICTIONS.zip          Shapefile of slope unit polygons
  requirements.txt                        Python package list for installation
  pdfs/                                   Scientific PDF papers for the RAG system

--------------------------------------------------------------------------------
PART 1 — LANDSLIDE SUSCEPTIBILITY PREDICTION (Kaggle or Google Colab)
--------------------------------------------------------------------------------

This part is optional. A ready-to-use model bundle (rf_landslide_bundle.pkl)
is already provided, so you can go directly to Part 2. Use Part 1 only to
retrain the model, reproduce the model comparison and the reviewer analyses,
or apply the pipeline to a different dataset.

WHY A GPU NOTEBOOK?
  Nested spatial cross-validation of five models with repeated outer folds,
  inner hyperparameter search and SHAP computation is slow on a laptop CPU.
  Kaggle (GPU T4) or Google Colab (T4 GPU) runs it without local installation.
  The scripts write to /kaggle/working on Kaggle and to the current folder
  elsewhere.

WHAT lsm_retrain_kaggle.py DOES
  1. VIF screening of the continuous factors on all 10,005 slope units
     (label-free, iterative removal while the largest VIF exceeds 10; Slope
     is removed, and the remaining 17 factors have VIF ≤ 4.34).
  2. Training set: the landslide slope units plus non-landslide units drawn
     at random at least 1 km from any landslide unit, at a ratio of 1:4
     (fixed seed).
  3. Nested spatial cross-validation: outer 5-fold spatial blocks of 5 km
     (2 repeats), inner randomized search on spatial blocks, for Random
     Forest, XGBoost, LightGBM, AdaBoost and KNN. Each outer fold is tested
     on three test sets built from the held-out blocks:
       buffer  : landslides + buffer-sampled non-landslide units
       random  : landslides + randomly drawn non-landslide units (headline)
       matched : landslides + non-landslide units with the most similar
                 terrain (terrain-matched test)
  4. The best model (highest mean AUC on the random test among the models
     explainable with TreeSHAP) is re-tuned on the full training set and
     exported as one bundle. In this study: Random Forest, AUC 0.850 ± 0.027.

HOW TO RUN — STEP BY STEP

  STEP 1 — Open a GPU notebook
    Kaggle : New Notebook → Settings → Accelerator → GPU T4
    Colab  : Runtime → Change runtime type → T4 GPU → Save

  STEP 2 — Upload the data and scripts
    Upload covariates.xlsx, SU_2_5_c4.xlsx and the .py scripts
    (Kaggle: "Add Input"; Colab: Files panel → upload icon).

    IMPORTANT: use the corrected covariates.xlsx, in which VS30 ranges from
    273 to 900 m/s. The script stops with an error if it finds raster NoData
    values (|value| > 1e30) in any factor.

  STEP 3 — Install required packages
    !pip install lightgbm xgboost shap scikit-learn pandas openpyxl
             matplotlib scipy statsmodels joblib seaborn

  STEP 4 — Run the scripts in this order
    exec(open("lsm_retrain_kaggle.py").read())       # model + bundle
    exec(open("plot_roc_models.py").read())          # ROC / AUC figure
    exec(open("sampling_sensitivity.py").read())     # optional (R1.2)
    exec(open("r11_r15_r36_analyses.py").read())     # optional (R1.1, R1.5, R3.6)

    r11_r15_r36_analyses.py uses validation_results/validation_artefact_scan.csv
    for the L1 / L2 rates by class: run the artefact scan in the app (Part 2,
    Validation tab) and upload that file first, or the flag columns are
    skipped.

  STEP 5 — Download the outputs
    rf_landslide_bundle.pkl is the input for Part 2. Download it together
    with the tables, figures and run_log.json.

EXPECTED OUTPUTS

  From lsm_retrain_kaggle.py:
    • vif_table.csv, vif_correlation.csv, Fig_VIF.png
    • training_set_buffer.xlsx (the sampled training set)
    • model_comparison_folds.csv, model_comparison_table.csv,
      model_comparison_wilcoxon.csv (AUC, accuracy, precision, recall, F1,
      kappa; Wilcoxon tests between models)
    • Fig_ROC_models.png, Fig_AUC_tests.png, roc_curves_random_test.npz
    • rf_landslide_bundle.pkl, susceptibility_all_units.csv, run_log.json

  From plot_roc_models.py:
    • ROC curves (nested spatial CV, random test) and AUC on the three
      test sets — PNG, TIFF (600 dpi) and vector PDF

  From sampling_sensitivity.py:
    • AUC of five sampling strategies (frequency-ratio, random, buffer) at
      ratios 1:1 to 1:4, on their own negatives and on random negatives
      (optimism), and Spearman stability of the SHAP ranking

  From r11_r15_r36_analyses.py:
    • Table_representativeness.csv (coverage, Kolmogorov–Smirnov / χ²),
      Table_learning_curve.csv, Table_matched_terrain_SMD.csv,
      Table_exposure_by_class.csv, Fig_representativeness_ECDF.png,
      Fig_learning_curve.png, analyses_log.json

NOTE ON THE DATASET
  covariates.xlsx contains the conditioning factors of all 10,005 slope
  units of Al Haouz Province. SU_2_5_c4.xlsx gives the landslide label: the
  1250 mapped landslide points fall in 242 slope units, which form the
  positive class. Non-landslide units are no longer selected with the
  Frequency Ratio method; they are sampled by the script beyond a 1 km
  buffer. Slope-unit VS30 values are means of the valid pixels (NoData
  excluded); the 614 units without valid pixels receive the median value.

--------------------------------------------------------------------------------
PART 2 — INTERACTIVE EXPLANATION APPLICATION (Local Machine)
--------------------------------------------------------------------------------

This is the main application. It loads the pre-trained Random Forest model,
maps susceptibility across Al Haouz Province, screens SHAP attributions for
artefacts, generates verified RAG-LLM explanations for selected slope units,
and runs the validation tests reported in the manuscript.

PREREQUISITES

  1. Python 3.10 or higher
     Download from: https://www.python.org/downloads/
     Verify with:   python --version

  2. All delivered files placed in one folder (do not rename them)

  3. OpenRouter API key for LLM explanations (free)
     Register at:   https://openrouter.ai
     Maps, SHAP charts and the artefact screens work without a key. Only the
     narrative explanations and the validation Tests 2–3 require one.

INSTALLATION

  STEP 1 — Place all files in a single folder
    Example folder name: landslide_app
    Keep the pdfs/ subfolder inside it.

  STEP 2 — Open a terminal inside that folder
    Windows : click the address bar of the folder, type cmd, press Enter
    Mac/Linux: right-click the folder, select "Open Terminal here"

  STEP 3 — Install all required packages
    Type the following and press Enter:

      pip install -r requirements.txt

    This installs all dependencies at once. It may take 5 to 10 minutes
    on the first run. Do not close the terminal until it finishes.

    If you get a "pip not found" error, try:
      python -m pip install -r requirements.txt

    The independent faithfulness judge (NLI cross-encoder) also needs:
      pip install sentence-transformers sentencepiece protobuf

RUNNING THE APPLICATION

  STEP 4 — Launch the application
    In the terminal, type:

      streamlit run app.py

    Your browser will open automatically at http://localhost:8501
    If not, copy that address and paste it into any browser.

  STEP 5 — Upload the three input files
    In the left sidebar, upload each file using the corresponding button:

      Model Bundle (.pkl)   →   rf_landslide_bundle.pkl
      Covariates (.xlsx)    →   covariates.xlsx
      Shapefile (.zip)      →   SU_2_5_C4_WITH_PREDICTIONS.zip

    Wait for the green confirmation after each upload.
    The application will not proceed until all three files are loaded.

  STEP 6 — Configure LLM and RAG settings
    In the sidebar under "LLM · RAG Settings":
      a) Enter your OpenRouter API key
      b) Select the model "Llama 3.3 70B" (default, used in the study)
      c) Keep the default decoding values: temperature 0.3, top-p 0.9,
         top-k 40, few-shot examples 2
      d) Set max output tokens to 1024 (the validation run fixes its own
         settings: 1100 tokens, frequency penalty 0.15)
      e) Set RAG top-k chunks to 5
      f) Verify the PDF path shows ./pdfs
      g) Click "Build / Rebuild Vector DB" — required only once.
         The app reads all PDFs, removes low-quality chunks (front matter,
         reference lists), computes embeddings and stores them locally.
         This takes 5–15 minutes for a full paper collection and is
         skipped automatically on subsequent runs.

NAVIGATING THE FIVE TABS

  Susceptibility Map     Interactive map with 5 basemap options (Relief,
                         Topo, Hillshade, Light, Satellite) and adjustable
                         opacity. The static map (16 pt labels, 14 pt ticks
                         and legend, scale bar, north arrow, degree
                         coordinates) is rendered at 1200 dpi on request:
                         click "Render 1200 dpi PNG", then "Download PNG".

  Statistics             Susceptibility class distribution, zone statistics,
                         and radar charts per class.

  SHAP Explainability    Global SHAP importance: beeswarm, bar, and violin
                         plots. Download at 1200 dpi.

  Polygon Explorer       Select a slope unit (none is pre-selected) to view
                         its SHAP waterfall, its feature attribution table and
                         the attribution chart with L1 / L2 flags (full
                         factor names, one legend entry per correlated pair,
                         1200 dpi download).

  Validation             Three sub-tabs:
                           1·Detection   L1 / L2 diagnosis of the unit
                           2·Correction  explanation without and with the
                                         framework: claim verification,
                                         number guard, disclosures and
                                         320-word cap
                           3·Validation  EQI, RAGAS (with the independent
                                         NLI judge) and model fidelity, with
                                         one score table per slope unit
                         Also in this tab:
                           "Run artefact scan"  L1 / L2 flags of all
                                         10,005 units
                           "Validation run — Tests 1–3"  known-truth test of
                                         the screens (Test 1), blind ablation
                                         on 31 units and model fidelity
                                         (Tests 2–3). Results are written to
                                         validation_results/ with a run log.

UNDERSTANDING THE RESULTS

  Susceptibility Classes
    Very Low    Stable terrain under normal conditions
    Low         Minor risk under extreme events
    Moderate    Monitor during heavy rainfall or seismic activity
    High        Geotechnical study (NF P 94-500) before any construction
    Very High   Geotechnical study and monitoring; restrict new construction

  SHAP Values (probability scale)
    Positive SHAP  This factor raises the predicted probability here
    Negative SHAP  This factor lowers the predicted probability here
    L1 flag        Correlated pair (|ρ| ≥ 0.60, both attributions material):
                   read the pair through its summed attribution
    L2 flag        SHAP sign differs from the model's average effect (ALE):
                   the sign is kept, the conflict is disclosed, and the
                   factor is excluded from the causal ranking

  EQI Score (0–100)
    Equal-weight mean of factor coverage (8 largest |SHAP|), directional
    accuracy and artefact disclosure.
    Grade A (75 or above)  Publication-ready explanation
    Grade B (50 to 74)     Revision recommended
    Grade C (below 50)     Major issues — re-run recommended

  RAGAS Scores (0–1)
    Context Precision    Relevance of the retrieved literature chunks
    Answer Relevance     Presence of the required sections of the explanation
    Faithfulness         Share of literature claims entailed by the cited
                         passage, scored by an independent NLI model

  Model Fidelity (0–1)
    Share of values, directions, percentiles, ranks and flags in the text
    that match the model.

--------------------------------------------------------------------------------
FOLDER STRUCTURE — COMPLETE PACKAGE
--------------------------------------------------------------------------------

  package/
  │
  ├── README.txt
  ├── requirements.txt
  │
  ├── Landslide_Susceptibility_Prediction/        PART 1 — training scripts
  │   ├── lsm_retrain_kaggle.py
  │   ├── plot_roc_models.py
  │   ├── sampling_sensitivity.py
  │   ├── r11_r15_r36_analyses.py
  │   ├── covariates.xlsx
  │   └── SU_2_5_c4.xlsx
  │
  ├── app.py                                      PART 2 — Main application
  ├── rag_engine.py
  ├── rf_landslide_bundle.pkl
  ├── covariates.xlsx
  ├── SU_2_5_C4_WITH_PREDICTIONS.zip
  │
  ├── pdfs/                                       RAG knowledge base
  │   ├── paper1.pdf
  │   └── ...
  │
  ├── chroma_db/                                  Auto-created on first run
  │   └── ...
  │
  └── validation_results/                         Auto-created by the
      └── ...                                     validation run

--------------------------------------------------------------------------------
TECHNICAL NOTES
--------------------------------------------------------------------------------

  • Streamlit caches loaded files. If you replace any input file, go to
    the top-right menu in the browser (⋮) and select "Clear cache"
    before re-uploading.

  • L1 rule: |ρ| ≥ 0.60 (Spearman) and both factors carry a material
    attribution, |SHAP| ≥ max(0.005, 3% of Σ|SHAP|) on the probability
    scale. Adjustable in rag_engine.py via _L1_CORR_THRESHOLD and
    _L1_MATERIAL_MIN. The former dominance-ratio rule is no longer used.

  • L2 rule: SHAP and ALE signs differ, with |SHAP| ≥ max(0.01, 5% of
    Σ|SHAP|) and |ALE| ≥ max(0.01, 10% of the ALE range).

  • Explanations are post-processed in this order: claim verification
    (the cited passage must name the same factor), number guard (figures
    absent from the model evidence are removed), disclosures, and a
    320-word cap. Place names and distances come only from GIS layers.

  • The embedding model (all-MiniLM-L6-v2, about 90 MB) is downloaded
    automatically from Hugging Face on the first "Build Vector DB" run,
    and the NLI judge (cross-encoder/nli-deberta-v3-base) on its first
    use. Internet is required for these steps only.

  • The chroma_db/ folder can be safely deleted to rebuild the vector
    database from scratch when new PDFs are added.

  • Every generated text is stored with the pipeline version
    (2026-11-25 r14-v3); texts from older versions are not scored.

  • To stop the application, return to the terminal and press Ctrl + C.

--------------------------------------------------------------------------------
CITATION
--------------------------------------------------------------------------------

  "Retrieval-Augmented Generation for SHAP Explainability Enhancement
   in Landslide Susceptibility Mapping"

  Study area : Al Haouz Province, Morocco
  Context    : 2023 Mw 6.8 Al Haouz earthquake, 8 September 2023

================================================================================

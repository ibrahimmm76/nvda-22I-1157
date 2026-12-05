"""Frozen decision policy: validation, drift, retraining and quality-gate thresholds.

These constants are part of the submitted source and are deliberately NOT read
from the environment, so they cannot change after the source freeze.
Rationale for every value: DECISIONS.md.
"""

# ---- data -----------------------------------------------------------------
MIN_HISTORY_FOR_FEATURES = 30      # rows needed to compute 20-day windows + warm-up
MIN_TRAIN_ROWS = 300               # labeled rows needed to (re)train
MAX_REJECTED_FRACTION = 0.20       # more invalid rows than this in a snapshot -> abstain

# ---- model ----------------------------------------------------------------
MODEL_FAMILY = "logreg"            # chosen by walk-forward comparison (DECISIONS.md D4)
LOGREG_C = 0.003                   # very strong L2 shrinkage (walk-forward best Brier, DECISIONS D4)
TRAIN_WINDOW = 500                 # most recent labeled rows used for fitting (~2 trading years)
HOLDOUT_ROWS = 60                  # chronological tail used by the quality gate
BASELINE_WINDOW = 60               # instructor baseline: UP fraction over last 60 labels
BASELINE_CLIP = (0.05, 0.95)

# ---- drift ----------------------------------------------------------------
DRIFT_RECENT_WINDOW = 20           # most recent valid bars
DRIFT_REFERENCE_WINDOW = 250       # bars before the recent window (about 1 trading year)
DRIFT_KS_THRESHOLD = 0.35          # KS statistic threshold
DRIFT_P_THRESHOLD = 0.01           # and p-value must be below this
PERF_MIN_MATURED = 10              # matured forecasts needed for performance drift
PERF_BRIER_MARGIN = 0.05           # rolling Brier worse than baseline by this -> drift
PERF_WINDOW = 20

# ---- quality gate ---------------------------------------------------------
GATE_BASELINE_TOLERANCE = 0.005    # candidate Brier <= baseline Brier + tol
GATE_INCUMBENT_TOLERANCE = 0.002   # candidate Brier <= incumbent Brier + tol
GATE_MIN_INCUMBENT_OOS = 20        # incumbent compared only on >= 20 rows it was not trained on
GATE_MIN_PROB_STD = 1e-4           # reject degenerate constant predictors
RETRAIN_COOLDOWN_EVENTS = 5        # min events between drift-triggered retrains

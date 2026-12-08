"""Baselines and gradient-boosted / linear predictors.

Every model maps a sample to a score; higher = an incident onset is more likely within the horizon.

Baselines (no training)
    B0_persistence   1 / (1 + minutes since the last alert). "Incidents follow incidents."
    B1_error_rate    max log ratio of error-like / fatal-like lines vs the trailing 24 h. "Alert on error spikes."
    B2_novelty       number of never-seen-before templates in the last hour. "Alert on new messages."
Learned
    M3_logreg_U      logistic regression, universal features
    M3s_logreg_US    logistic regression, universal + semantic
    M4_lgbm_P        LightGBM on system-specific template counts (the classic in-domain approach)
    M5_lgbm_U        LightGBM, universal features
    M5s_lgbm_US      LightGBM, universal + semantic           <- transferable model
    A1_lgbm_S        LightGBM, semantic only                  (ablation)
    M6_lgbm_USP      LightGBM, universal + semantic + specific <- in-domain flagship
LightGBM models are trained with 3 seeds; the reported score is the mean of the 3 probability outputs.
"""
from __future__ import annotations

import numpy as np

BASELINES = {
    "B0_persistence": lambda d, i: 1.0 / (1.0 + d.col("base_mins_since_alert", i)),
    "B1_error_rate": lambda d, i: np.maximum(d.col("lr_sev2", i), d.col("lr_sev3", i)),
    "B2_novelty": lambda d, i: d.col("novel_h1", i) + 1e-3 * d.col("novel_24h", i),
}

LEARNED = {
    "M3_logreg_U": ("logreg", "U"),
    "M3s_logreg_US": ("logreg", "US"),
    "M4_lgbm_P": ("lgbm", "P"),
    "M5_lgbm_U": ("lgbm", "U"),
    "M5s_lgbm_US": ("lgbm", "US"),
    "A1_lgbm_S": ("lgbm", "S"),
    "M6_lgbm_USP": ("lgbm", "USP"),
}
SEEDS = (0, 1, 2)


class Fitted:
    """A trained model: list of estimators (one per seed) + the column names it expects."""

    def __init__(self, kind, ests, names, best_iters=None):
        self.kind, self.ests, self.names, self.best_iters = kind, ests, names, best_iters or []

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([e.predict_proba(X)[:, 1] for e in self.ests], axis=0)

    def importance(self, top: int = 25) -> list[tuple[str, float]]:
        if self.kind != "lgbm":
            coef = np.abs(self.ests[0][-1].coef_[0])
            order = np.argsort(-coef)[:top]
            return [(self.names[i], float(coef[i])) for i in order]
        g = np.mean([e.booster_.feature_importance("gain") for e in self.ests], axis=0)
        g = g / max(g.sum(), 1e-12)
        order = np.argsort(-g)[:top]
        return [(self.names[i], float(g[i])) for i in order]


def fit(kind: str, Xtr, ytr, Xva, yva, names, seeds=SEEDS) -> Fitted:
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
        m.fit(Xtr, ytr)
        return Fitted(kind, [m], names)
    import lightgbm as lgb
    ests, iters = [], []
    for s in seeds:
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                               random_state=s, n_jobs=6, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(150, first_metric_only=True, verbose=False)])
        ests.append(m)
        iters.append(int(m.best_iteration_ or m.n_estimators))
    return Fitted(kind, ests, names, iters)

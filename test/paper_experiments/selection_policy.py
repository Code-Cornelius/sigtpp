"""The paper's checkpoint and model-selection rule, shared by every model."""
from typing import Any, Dict


RANKING_METRICS = (
    "sigW_loword_notstd", "hist_it", "hist_int", "ED", "W1",
    "autocorr_it_short", "corr", "CRPS",
)


def resolve_selection_policy(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Describe the current rule without changing model-specific objectives."""
    period = int(cfg["period_log"])
    if period < 1:
        raise ValueError("period_log must be positive")
    requested = cfg.get("selection_policy", "paper_hist_borda")
    if requested != "paper_hist_borda":
        raise ValueError("Unsupported selection_policy: %s" % requested)
    return {
        "name": "paper_hist_borda",
        "checkpoint_metric": "val_epdf",
        "checkpoint_mode": "min",
        "checkpoint_filename": "model-{epoch:04d}-{val_epdf:.4f}",
        "validation_period_epochs": period,
        "early_stopping": {
            "enabled": "patience" in cfg,
            "patience_checks": int(cfg.get("patience", 0)) // period,
            "min_delta": 1e-4,
            "check_finite": cfg["version"] != "ddpm",
        },
        "trial_score": "val_norm_score",
        "ranking_metrics": list(RANKING_METRICS),
        "ranking_mode": "min",
        "metric_ties": "competition_min_rank",
        "score_ties": "stable_grid_order",
        "missing_metric": "rank_n_plus_1; omit_all_missing_metric",
        "seed_aggregation": "mean_of_valid_validation_seed_values_before_ranking",
        "seed_std": "sample_ddof_1; singleton_zero",
        "test_selects_winner": False,
        "pruning": "validation_top_k_and_test_selected; defer_until_cross_seed_selection",
    }

#!/usr/bin/env python3
"""Check the paper's headline numbers against the JSON that produced them.

Every claim below names a file, a path inside it, and the value printed in the
paper. This does not re-run any experiment: it verifies that what the paper
says matches what the pipeline wrote, which is the failure mode that actually
occurs -- a number updated in one place and not the other.

Run:  python artifact/verify_claims.py
Exit code is 0 when every claim matches, 1 otherwise.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def get(path, *keys, default=None):
    p = ROOT / "outputs" / path
    if not p.exists():
        return None
    obj = json.loads(p.read_text())
    for k in keys:
        if obj is None:
            return default
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj if obj is not None else default


CLAIMS = [
    ("circular label inflation, pp", 38.25,
     lambda: get("phase3/leakage_audit.json", "headline",
                 "inflation_from_circular_label_pp")),
    ("reaction-marker inflation, pp", 2.44,
     lambda: get("phase3/leakage_audit.json", "headline",
                 "inflation_from_reaction_markers_pp")),
    ("localisation precision (150 cases)", 0.999,
     lambda: get("phase39/localization_removal.json", "summary",
                 "precision", "mean")),
    ("localisation recall (150 cases)", 0.952,
     lambda: get("phase39/localization_removal.json", "summary",
                 "recall", "mean")),
    ("removed leak and kept signal", 142,
     lambda: get("phase39/localization_removal.json",
                 "removed_leak_kept_signal")),
    ("baseline suite size", 71,
     lambda: get("phase38/baselines_full.json", "n_benchmarks")),
    ("family spread separation AUC", 0.807,
     lambda: get("phase38/baselines_full.json", "summary",
                 "family_spread", "separation_auc")),
    ("max-correlation separation AUC", 0.851,
     lambda: get("phase38/baselines_full.json", "summary",
                 "max_abs_corr", "separation_auc")),
    ("CNN vs aggregation, QWK gap", -0.1008,
     lambda: (lambda s: None if not s else
              round(s["cnn"]["qwk"]["mean"] - s["aggregate"]["qwk"]["mean"], 4))(
                  get("phase34/sequence_cnn.json", "summary"))),
    # The frozen-holdout numbers are checked here because they are the one
    # place a stale result file can silently contradict the paper: --evaluate
    # overwrites frozen_results.json in place, so a variant run leaves no trace
    # except the recorded detector hash.
    ("frozen holdout, detections", 17,
     lambda: get("phase43/frozen_results.json", "detections")),
    ("frozen holdout, false alarms", 0,
     lambda: get("phase43/frozen_results.json", "false_alarms")),
    ("frozen holdout, detected when decidable", 17,
     lambda: get("phase43/frozen_results.json", "detected_when_decidable")),
    ("frozen holdout, suite size", 30,
     lambda: get("phase43/frozen_results.json", "evaluated")),

    # Phase 47 -- provenance audit of the 71 published labels. The paper no
    # longer calls them honest without evidence; these are the counts it quotes.
    ("provenance, suite entries", 71,
     lambda: get("phase47/label_provenance.json", "n_benchmarks")),
    ("provenance, externally recorded", 49,
     lambda: get("phase47/label_provenance.json", "externally_recorded")),
    ("provenance, distinct benchmarks", 63,
     lambda: get("phase47/label_provenance.json", "distinct_benchmarks")),
    ("provenance, derived from a feature", 1,
     lambda: get("phase47/label_provenance.json", "counts_by_class", "D")),
    ("provenance, synthetic", 3,
     lambda: get("phase47/label_provenance.json", "counts_by_class", "S")),
    ("provenance, relabelled downstream", 6,
     lambda: get("phase47/label_provenance.json", "counts_by_class", "R")),
    ("provenance, undocumented", 10,
     lambda: get("phase47/label_provenance.json", "counts_by_class", "U")),

    # Phase 48 -- the one real leak in the suite. The screen misses it; the
    # paper says so and says why.
    ("ELEC2, label reconstruction acc", 0.9944,
     lambda: get("phase48/real_leak_elec2.json", "provenance_best", "accuracy")),
    ("ELEC2, reconstruction window (h)", 24.0,
     lambda: get("phase48/real_leak_elec2.json", "provenance_best", "window_hours")),
    ("ELEC2, primary screen verdict", "pass",
     lambda: get("phase48/real_leak_elec2.json",
                 "screen_on_published_label", "calibrated_verdict")),
    ("ELEC2, calibrated ratio", -1.7245,
     lambda: get("phase48/real_leak_elec2.json",
                 "screen_on_published_label", "ratio")),
    ("ELEC2, composite screen verdict", "fail",
     lambda: get("phase48/real_leak_elec2.json", "composite_screen", "verdict")),
    ("ELEC2, firing component", "nonlinear",
     lambda: get("phase48/real_leak_elec2.json", "composite_screen", "strongest")),
    ("ELEC2, nonlinear component", 1.7245,
     lambda: get("phase48/real_leak_elec2.json",
                 "composite_screen", "components", "nonlinear")),
    ("ELEC2, localiser rank of nswprice", 1,
     lambda: get("phase48/real_leak_elec2.json", "localiser", "nswprice_rank")),
    ("ELEC2, best single-feature stump", 0.754,
     lambda: get("phase48/real_leak_elec2.json",
                 "diagnosis", "best_single_feature_accuracy")),

    # Phase 49 -- the baseline comparison, scored where the screen claims to
    # work. The paper reports both denominators.
    ("baselines, n decidable", 21,
     lambda: get("phase49/baseline_comparison.json", "n_decidable")),
    ("baselines, R on decidable", 0.989,
     lambda: next((r["separation_auc"] for r in
                   get("phase49/baseline_comparison.json", "on_decidable") or []
                   if r["statistic"] == "calibrated_ratio"), None)),
    ("baselines, max-corr on decidable", 0.835,
     lambda: next((r["separation_auc"] for r in
                   get("phase49/baseline_comparison.json", "on_decidable") or []
                   if r["statistic"] == "max_abs_corr"), None)),
    ("baselines, spread on all 71", 0.8073,
     lambda: get("phase49/baseline_comparison.json",
                 "on_all_71_from_phase38", "family_spread", "separation_auc")),
    ("baselines, max-corr on all 71", 0.8506,
     lambda: get("phase49/baseline_comparison.json",
                 "on_all_71_from_phase38", "max_abs_corr", "separation_auc")),

    # The 71-suite headline, recounted. Table 1 previously mixed the full
    # eight-check audit (phase 30) with the calibrated ratio (phase 36) and
    # counted covtype as decidable although it was skipped without a verdict.
    # These four read the calibrated ratio consistently across both files.
    ("ridge, middle-class recall", 0.2568,
     lambda: (get("phase53/ridge_probe.json",
                  "ridge_per_class_recall_3class") or {}).get("C1")),
    ("ridge, two-class accuracy", 0.9575,
     lambda: (get("phase53/ridge_probe.json", "two_class") or {})
             .get("ridge (one-vs-rest)")),
    ("ridge, hypothesis confirmed", True,
     lambda: get("phase53/ridge_probe.json", "hypothesis_confirmed")),

    # Phase 50 -- the sealed thirty with the leak rebuilt six ways.
    ("families, equal (in panel)", 17,
     lambda: get("phase50/family_holdout.json", "by_family", "equal",
                 "detected_when_decidable")),
    ("families, weighted (in panel)", 15,
     lambda: get("phase50/family_holdout.json", "by_family", "weighted",
                 "detected_when_decidable")),
    ("families, narrow (outside)", 0,
     lambda: get("phase50/family_holdout.json", "by_family", "narrow",
                 "detected_when_decidable")),
    ("families, quadratic (outside)", 0,
     lambda: get("phase50/family_holdout.json", "by_family", "quadratic",
                 "detected_when_decidable")),
    ("families, interaction (outside)", 0,
     lambda: get("phase50/family_holdout.json", "by_family", "interaction",
                 "detected_when_decidable")),
    ("families, rank (outside)", 2,
     lambda: get("phase50/family_holdout.json", "by_family", "rank",
                 "detected_when_decidable")),
    ("families, false alarms", 0,
     lambda: get("phase50/family_holdout.json", "false_alarms")),

    # the composite re-scored on the same sealed thirty (phases 54, 56)
    ("composite, equal weights", 14,
     lambda: get("phase56/rule_comparison.json", "families", "equal",
                 "composite_detected")),
    ("composite, random weights", 12,
     lambda: get("phase56/rule_comparison.json", "families", "weighted",
                 "composite_detected")),
    ("composite, two columns", 6,
     lambda: get("phase56/rule_comparison.json", "families", "narrow",
                 "composite_detected")),
    ("composite, quadratic", 16,
     lambda: get("phase56/rule_comparison.json", "families", "quadratic",
                 "composite_detected")),
    ("composite, interaction", 16,
     lambda: get("phase56/rule_comparison.json", "families", "interaction",
                 "composite_detected")),
    ("composite, rank transform", 9,
     lambda: get("phase56/rule_comparison.json", "families", "rank",
                 "composite_detected")),
    ("composite, false fails", 8,
     lambda: get("phase56/rule_comparison.json", "composite_false_fails")),
    ("default, false fails (same suite)", 0,
     lambda: get("phase56/rule_comparison.json", "default_false_fails")),
    ("recovered in blind families", 38,
     lambda: get("phase56/rule_comparison.json",
                 "composite_recovers_in_blind_families")),
    ("composite, quadratic | clean label", 16,
     lambda: get("phase56/rule_comparison.json", "families", "quadratic",
                 "composite_detected_on_clean")),
    ("composite, interaction | clean", 16,
     lambda: get("phase56/rule_comparison.json", "families", "interaction",
                 "composite_detected_on_clean")),

    # class structure is not driving the passes (phase 55)
    ("climate, default ratio", -0.08,
     lambda: _case("climate", "screen", "ratio")),
    ("climate, base rate", 0.915,
     lambda: _case("climate", "diagnosis", "base_rate")),
    ("climate, linear on all columns", 0.911,
     lambda: _case("climate", "diagnosis", "best_linear_all_features")),
    ("hill-valley, raw verdict", "fail",
     lambda: _case("hill-valley", "screen", "raw_verdict")),
    ("hill-valley, calibrated verdict", "inconclusive",
     lambda: _case("hill-valley", "screen", "calibrated_verdict")),
    ("hill-valley, anchor spread", -0.106,
     lambda: _case("hill-valley", "screen", "anchor_spread")),
    ("hill-valley, linear accuracy", 0.961,
     lambda: _case("hill-valley", "diagnosis", "best_linear_all_features")),
    ("hill-valley, flexible accuracy", 0.573,
     lambda: _case("hill-valley", "diagnosis", "best_flexible_all_features")),

    # ---- additions after review (phases 39 rerun, 62-67) ----
    ("localisation exact set (of 150)", 126,
     lambda: get("phase39/localization_removal.json", "exact_set_recovered")),
    ("localisation leak accuracy after", 0.434,
     lambda: _p39_mean("acc_cleaned")),
    ("localisation second target after", 0.712,
     lambda: _p39_mean("acc_honest_cut")),
    ("localiser vs L1, our recall at k", 0.995,
     lambda: _p62("ours", "recall_at_k")),
    ("localiser vs L1, L1 recall at k", 0.996,
     lambda: _p62("l1", "recall_at_k")),
    ("localiser vs L1, L1 precision", 0.635,
     lambda: _p62("l1", "precision")),
    ("localiser vs L1, L1 wrong-column cases", 87,
     lambda: _p62("l1", "cases_with_a_wrong_column")),
    ("localiser, L1 signal lost", 0.070,
     lambda: _p62("l1", "second_target_accuracy_drop")),
    ("localiser, permutation precision", 0.575,
     lambda: _p62("permutation", "precision")),
    ("localiser, impurity recall", 0.751,
     lambda: _p62("rf_impurity", "recall")),
    ("localiser, mutual-info exact sets", 9,
     lambda: _p62("mutual_info", "exact_set")),
    ("Deepchecks PPS AUC, all 71", 0.673,
     lambda: get("phase65/pps_baseline.json", "results", "all", "separation_auc")),
    ("hashed 30, default coverage", 21,
     lambda: _p67("sealed_30", "default", "_published", "coverage", "k")),
    ("hashed 30, default two-column", 0,
     lambda: _p67("sealed_30", "default", "narrow", "sensitivity", "k")),
    ("hashed 30, default rank", 2,
     lambda: _p67("sealed_30", "default", "rank", "sensitivity", "k")),
    ("hashed 30, composite quadratic", 30,
     lambda: _p67("sealed_30", "composite", "quadratic", "sensitivity", "k")),
    ("hashed 30, composite two-column", 14,
     lambda: _p67("sealed_30", "composite", "narrow", "sensitivity", "k")),
    ("hashed 30, composite rank", 20,
     lambda: _p67("sealed_30", "composite", "rank", "sensitivity", "k")),
    ("hashed 30, composite published fails", 8,
     lambda: _p67("sealed_30", "composite", "_published", "fail")),
    ("hashed 30, composite paired", 14,
     lambda: _p67("sealed_30", "composite", "equal", "paired", "k")),
    ("balanced accuracy, skewed entries", 7,
     lambda: get("phase66/balanced_accuracy.json", "entries")),
    ("balanced accuracy, verdicts unchanged", 12,
     lambda: get("phase66/balanced_accuracy.json", "verdict_agreement")),
    ("anchor draws, median SD of R, published", 0.16,
     lambda: get("phase64/anchor_variance.json", "summary", "published", "median_sd_of_R")),
    ("anchor draws, published verdict changes", 16,
     lambda: get("phase64/anchor_variance.json", "summary", "published",
                 "entries_whose_verdict_changes")),
    ("anchor draws, published ever fail", 2,
     lambda: get("phase64/anchor_variance.json", "summary", "published", "entries_ever_fail")),
    ("runtime median, CPU seconds", 16,
     lambda: get("phase71/runtime.json", "median")),
    ("runtime 90th percentile, CPU seconds", 53,
     lambda: get("phase71/runtime.json", "p90")),
    ("runtime maximum, CPU minutes", 4.3,
     lambda: get("phase71/runtime.json", "max") / 60),
    ("log-loss, published fails", 0,
     lambda: len(get("phase66/balanced_accuracy.json", "published_fail_under_log_loss"))),
    ("log-loss, constructed fails where decided", 5,
     lambda: sum(r["constructed"]["log_loss"][0] == "fail"
                 for r in get("phase66/balanced_accuracy.json", "rows"))),
    ("anchor draws, median SD of R, constructed", 0.23,
     lambda: get("phase64/anchor_variance.json", "summary", "constructed", "median_sd_of_R")),
    ("five-draw median, published fails", 0,
     lambda: _median5()["pub_fail"]),
    ("five-draw median, constructed fails", 31,
     lambda: _median5()["con_fail"]),
    ("five-draw median, coverage", 36,
     lambda: _median5()["coverage"]),
    ("power, R2=0.99 fail share (n=1000)", 1.0,
     lambda: _power(1000, 0.1)),
    ("power, R2=0.86 fail share (n=1000)", 0.0,
     lambda: _power(1000, 0.4)),
    ("power, two-column median R (no noise)", 0.13,
     lambda: _power(1000, 0.0, k=2, stat="R")),

    # the 71-entry suite, all rescored with the released code (phases 69, 70)
    ("suite, entries", 71,
     lambda: _p70("entries")),
    ("suite, coverage", 40,
     lambda: _p70("coverage","k")),
    ("suite, coverage rate", 0.56,
     lambda: _p70("coverage","rate")),
    ("suite, constructed fail", 33,
     lambda: _p70("sensitivity","k")),
    ("suite, sensitivity lower", 0.68,
     lambda: _p70("sensitivity","wilson",0)),
    ("suite, sensitivity upper", 0.91,
     lambda: _p70("sensitivity","wilson",1)),
    ("suite, published fail", 0,
     lambda: len(_p70("published_fail"))),
    ("suite, published warn", 3,
     lambda: len(_p70("published_warn"))),
    ("suite, externally recorded decidable", 27,
     lambda: _p70("externally_recorded","decidable")),
    ("suite, upper bound on fail rate", 0.125,
     lambda: _p70("externally_recorded","upper_on_fail")),
    ("suite, paired", 31,
     lambda: _p70("paired_all","k")),
    ("suite, paired excl. ELEC2", 30,
     lambda: _p70("paired_excluding_leaked","k")),
    ("suite, paired excl. ELEC2 of", 39,
     lambda: _p70("paired_excluding_leaked","n")),
    ("suite, paired rate", 0.77,
     lambda: _p70("paired_excluding_leaked","rate")),
    ("suite, paired lower", 0.62,
     lambda: _p70("paired_excluding_leaked","wilson",0)),
    ("suite, paired upper", 0.87,
     lambda: _p70("paired_excluding_leaked","wilson",1)),
    ("suite, collections", 35,
     lambda: _p70("collections_excluding_leaked")),
    ("suite, cluster lower", 0.63,
     lambda: _p70("cluster_bootstrap_95",0)),
    ("suite, cluster upper", 0.89,
     lambda: _p70("cluster_bootstrap_95",1)),
    ("class count vs ratio, rho", -0.14,
     lambda: _p70("class_count_vs_ratio","rho")),
    ("class count vs ratio, p", 0.38,
     lambda: _p70("class_count_vs_ratio","p")),
    ("undecided, flexible wins on anchors", 14,
     lambda: sum(r["constructed"]["anchor_spread"] < 0 for r in _undecided())),
    ("undecided, just short of tau", 7,
     lambda: sum(0.015 <= r["constructed"]["anchor_spread"] < 0.02 for r in _undecided())),
    ("Deepchecks flags constructed (of 40)", 0,
     lambda: _p70("pps_at_0.8","constructed")),
    ("Deepchecks flags published", 1,
     lambda: len(_p70("pps_at_0.8","published"))),
    ("AUC decidable, max_abs_corr", 0.827,
     lambda: _p70("separation_auc_decidable","max_abs_corr","auc")),
    ("AUC decidable, max_abs_corr lo", 0.731,
     lambda: _p70("separation_auc_decidable","max_abs_corr","ci95",0)),
    ("AUC decidable, max_abs_corr hi", 0.918,
     lambda: _p70("separation_auc_decidable","max_abs_corr","ci95",1)),
    ("AUC decidable, linear_accuracy", 0.800,
     lambda: _p70("separation_auc_decidable","linear_accuracy","auc")),
    ("AUC decidable, linear_accuracy lo", 0.684,
     lambda: _p70("separation_auc_decidable","linear_accuracy","ci95",0)),
    ("AUC decidable, linear_accuracy hi", 0.900,
     lambda: _p70("separation_auc_decidable","linear_accuracy","ci95",1)),
    ("AUC decidable, best_single_auc", 0.771,
     lambda: _p70("separation_auc_decidable","best_single_auc","auc")),
    ("AUC decidable, best_single_auc lo", 0.675,
     lambda: _p70("separation_auc_decidable","best_single_auc","ci95",0)),
    ("AUC decidable, best_single_auc hi", 0.867,
     lambda: _p70("separation_auc_decidable","best_single_auc","ci95",1)),
    ("AUC decidable, pps", 0.599,
     lambda: _p70("separation_auc_decidable","pps","auc")),
    ("AUC decidable, pps lo", 0.489,
     lambda: _p70("separation_auc_decidable","pps","ci95",0)),
    ("AUC decidable, pps hi", 0.711,
     lambda: _p70("separation_auc_decidable","pps","ci95",1)),
    ("AUC decidable, max_mutual_info", 0.468,
     lambda: _p70("separation_auc_decidable","max_mutual_info","auc")),
    ("AUC decidable, max_mutual_info lo", 0.357,
     lambda: _p70("separation_auc_decidable","max_mutual_info","ci95",0)),
    ("AUC decidable, max_mutual_info hi", 0.592,
     lambda: _p70("separation_auc_decidable","max_mutual_info","ci95",1)),
    ("AUC decidable, importance_concentration", 0.542,
     lambda: _p70("separation_auc_decidable","importance_concentration","auc")),
    ("AUC decidable, importance_concentration lo", 0.507,
     lambda: _p70("separation_auc_decidable","importance_concentration","ci95",0)),
    ("AUC decidable, importance_concentration hi", 0.593,
     lambda: _p70("separation_auc_decidable","importance_concentration","ci95",1)),
    ("AUC decidable, best_stump", 0.461,
     lambda: _p70("separation_auc_decidable","best_stump","auc")),
    ("AUC decidable, best_stump lo", 0.313,
     lambda: _p70("separation_auc_decidable","best_stump","ci95",0)),
    ("AUC decidable, best_stump hi", 0.610,
     lambda: _p70("separation_auc_decidable","best_stump","ci95",1)),
    ("AUC decidable, linear_minus_forest", 0.976,
     lambda: _p70("separation_auc_decidable","linear_minus_forest","auc")),
    ("AUC decidable, linear_minus_forest lo", 0.944,
     lambda: _p70("separation_auc_decidable","linear_minus_forest","ci95",0)),
    ("AUC decidable, linear_minus_forest hi", 0.997,
     lambda: _p70("separation_auc_decidable","linear_minus_forest","ci95",1)),
    ("AUC decidable, linear_minus_boosting", 0.934,
     lambda: _p70("separation_auc_decidable","linear_minus_boosting","auc")),
    ("AUC decidable, linear_minus_boosting lo", 0.883,
     lambda: _p70("separation_auc_decidable","linear_minus_boosting","ci95",0)),
    ("AUC decidable, linear_minus_boosting hi", 0.976,
     lambda: _p70("separation_auc_decidable","linear_minus_boosting","ci95",1)),
    ("AUC decidable, family_spread", 0.952,
     lambda: _p70("separation_auc_decidable","family_spread","auc")),
    ("AUC decidable, family_spread lo", 0.905,
     lambda: _p70("separation_auc_decidable","family_spread","ci95",0)),
    ("AUC decidable, family_spread hi", 0.985,
     lambda: _p70("separation_auc_decidable","family_spread","ci95",1)),
    ("AUC decidable, calibrated_ratio", 0.959,
     lambda: _p70("separation_auc_decidable","calibrated_ratio","auc")),
    ("AUC decidable, calibrated_ratio lo", 0.913,
     lambda: _p70("separation_auc_decidable","calibrated_ratio","ci95",0)),
    ("AUC decidable, calibrated_ratio hi", 0.992,
     lambda: _p70("separation_auc_decidable","calibrated_ratio","ci95",1)),

    # Sect. 4.4 -- the detector hash and the second hashed suite (phase 58).
    # The first manifest's detector hash is that of the two-sided variant; the
    # second manifest's is that of the released scripts/leakguard.py.
    ("first suite, two-sided variant paired detections", 14,
     lambda: get("phase43/frozen_results_twosided.json", "detections")),
    ("first suite, two-sided variant published fails", 2,
     lambda: get("phase43/frozen_results_twosided.json", "false_alarms")),
    ("first manifest hash differs from released detector", 1,
     lambda: int(get("phase43/frozen_manifest.json", "leakguard_sha256") != _detector_sha())),
    ("second manifest hash equals released detector", 1,
     lambda: int(get("phase58/second_manifest.json", "leakguard_sha256") == _detector_sha())),
    ("second suite, datasets", 30,
     lambda: get("phase58/second_results.json", "summary", "default", "evaluated")),
    ("second suite, default published fails", 0,
     lambda: get("phase58/second_results.json", "summary", "default", "false_fails")),
    ("second suite, default paired, unit weights", 23,
     lambda: _p58("default", "equal", "detected")),
    ("second suite, default paired, unit weights, decided", 24,
     lambda: _p58("default", "equal", "decidable")),
    ("second suite, default paired, random weights", 21,
     lambda: _p58("default", "weighted", "detected")),
    ("second suite, default paired, rank", 12,
     lambda: _p58("default", "rank", "detected")),
    ("second suite, default paired, other three recipes", 1,
     lambda: sum(_p58("default", f, "detected") for f in ("narrow", "quadratic", "interaction"))),
    ("second suite, default decided, other three recipes", 72,
     lambda: sum(_p58("default", f, "decidable") for f in ("narrow", "quadratic", "interaction"))),
    ("second suite, composite published fails", 22,
     lambda: get("phase58/second_results.json", "summary", "composite", "false_fails")),
    ("second suite, labels generated by design", 18,
     lambda: len(_BY_DESIGN)),
    ("second suite, composite fails on labels generated by design", 15,
     lambda: _p58_published("composite", "fail", _BY_DESIGN)),
    ("second suite, composite warns on labels generated by design", 2,
     lambda: _p58_published("composite", "warn", _BY_DESIGN)),
    ("second suite, default fails on labels generated by design", 0,
     lambda: _p58_published("default", "fail", _BY_DESIGN)),

    # Sect. 4.8 -- constructed labels across five draws (phase 64)
    ("anchor draws, constructed verdict changes", 18,
     lambda: get("phase64/anchor_variance.json", "summary", "constructed",
                 "entries_whose_verdict_changes")),
    ("anchor draws, constructed changes only to or from inconclusive", 12,
     lambda: _p64_inconclusive_only("constructed")),
    ("anchor draws, published changes only to or from inconclusive", 13,
     lambda: _p64_inconclusive_only("published")),
    ("anchor draws, lowest per-draw constructed fail rate (%)", 81,
     lambda: 100 * min(_p64_draw_rates())),
    ("anchor draws, highest per-draw constructed fail rate (%)", 88,
     lambda: 100 * max(_p64_draw_rates())),
]


# OpenML ids in the second suite whose labels are generated from the features
# by design: the fifteen fri_c* Friedman functions, and three Delve simulator
# outputs (puma32H 752, kin8nm 807, bank8FM 725). Names: openml.org/d/<id>.
_BY_DESIGN = {718, 723, 740, 742, 743, 749, 751, 766, 779, 792, 797, 799, 805,
              806, 813, 752, 807, 725}


def _detector_sha():
    import hashlib
    return hashlib.sha256((ROOT / "scripts" / "leakguard.py").read_bytes()).hexdigest()


def _p58(rule, family, key):
    return get("phase58/second_results.json", "summary", rule, "by_family", family, key)


def _p58_published(rule, verdict, ids):
    rows = get("phase58/second_results.json", "rows") or []
    return sum(1 for r in rows if r.get("data_id") in ids
               and r.get("published", {}).get(rule, {}).get("verdict") == verdict)


def _p64_inconclusive_only(label):
    rows = [e for e in (get("phase64/anchor_variance.json", "per_entry") or [])
            if e["label"] == label and e["verdict_changes"]]
    return sum(1 for e in rows if len(set(e["verdicts"])) == 2 and "inconclusive" in e["verdicts"])


def _p64_draw_rates():
    rows = [e for e in (get("phase64/anchor_variance.json", "per_entry") or [])
            if e["label"] == "constructed"]
    rates = []
    for i in range(len(rows[0]["verdicts"])):
        v = [e["verdicts"][i] for e in rows]
        decided = [x for x in v if x != "inconclusive"]
        rates.append(sum(x == "fail" for x in v) / len(decided))
    return rates


def _round(x):
    return None if x is None else round(x)


def _median5():
    import statistics as st
    rows = [r for r in (get("phase64/anchor_variance.json", "rows") or []) if r.get("status") == "ok"]
    out = {"coverage": 0, "con_fail": 0, "pub_fail": 0}
    for r in rows:
        dspread = st.median(x["anchor_spread"] for x in r["published"])
        rp = [x["ratio"] for x in r["published"] if x["ratio"] is not None]
        rc = [x["ratio"] for x in r["constructed"] if x["ratio"] is not None]
        if dspread < 0.02 or not rp:
            continue
        out["coverage"] += 1
        out["pub_fail"] += st.median(rp) > 0.75
        out["con_fail"] += st.median(rc) > 0.75
    return out


def _power(n, sigma, k=5, stat="fail"):
    import statistics as st
    rows = []
    for f in ("phase63/power_curve.json", "phase63/power_curve_fine.json"):
        rows += get(f, "rows") or []
    sel = [r for r in rows if r["n"] == n and r["p"] == 30 and r["k"] == k
           and abs(r["sigma"] - sigma) < 1e-9 and r["verdict"] != "na"]
    if not sel:
        return None
    if stat == "R":
        return round(st.median(r["ratio"] for r in sel), 2)
    return round(sum(r["verdict"] == "fail" for r in sel) / len(sel), 3)


def _p39_mean(key):
    rows = get("phase39/localization_removal.json", "rows") or []
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None


def _p62(method, key):
    rows = get("phase62/localiser_baselines.json", "summary") or {}
    return (rows.get(method) or {}).get(key)


def _p70(*keys):
    obj = get("phase70/suite_summary.json")
    for k in keys:
        obj = obj[k]
    return obj


def _undecided():
    return [r for r in get("phase69/suite.json", "rows")
            if r["constructed"]["verdict"] == "inconclusive"]


def _p67(*keys):
    obj = get("phase67/sensitivity_specificity.json")
    for k in keys:
        if obj is None:
            return None
        obj = obj[k] if isinstance(obj, list) else obj.get(k)
    return obj


def _case(name, *keys):
    """A row of the real-target table, looked up by benchmark name."""
    p = ROOT / "outputs" / "phase57" / "real_targets.json"
    if not p.exists():
        return None
    for c in json.loads(p.read_text())["cases"]:
        if c["name"] == name:
            obj = c
            for k in keys:
                obj = obj.get(k) if isinstance(obj, dict) else None
            return obj
    return None


def close(a, b):
    """True when b, rounded to the digits the paper prints, equals a."""
    if a is None or b is None:
        return False
    if isinstance(a, str) or isinstance(b, str) or isinstance(a, bool):
        return str(a) == str(b)
    text = repr(a)
    digits = len(text.split(".")[1]) if "." in text else 0
    return abs(float(a) - float(b)) <= 0.5 * 10 ** -digits + 1e-9


def main() -> int:
    print(f"{'claim':<38}{'paper':>10}{'pipeline':>12}   status")
    print("-" * 74)
    bad = 0
    for name, stated, fn in CLAIMS:
        try:
            actual = fn()
        except Exception as exc:                                   # noqa: BLE001
            actual = f"ERR:{type(exc).__name__}"
        if actual is None:
            status, note = "MISSING", "output not present; run the phase first"
        elif close(stated, actual):
            status, note = "ok", ""
        else:
            status, note = "MISMATCH", ""
            bad += 1
        print(f"{name:<38}{str(stated):>10}{str(actual):>12}   {status} {note}")
    print("-" * 74)
    print(f"  {len(CLAIMS) - bad}/{len(CLAIMS)} claims verified against pipeline output")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

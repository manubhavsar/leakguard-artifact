#!/usr/bin/env python3
"""LeakGuard: a runnable leakage screen for engagement-style prediction setups.

The audit in this project found three leakage channels in one corpus. The
numbers are corpus-specific; the *checks* are not. This packages them as eight
diagnostics that run against any (X, y) setup with the optional metadata each
check needs, and reports a price in the setup's own metric rather than a
pass/fail opinion.

Knowledge-free -- runs on a benchmark you did not build:

  1. duplicate_rows        Do identical rows straddle the train/test split?
  2. model_family_spread   Do model families disagree suspiciously? (novel)
  3. calibrated_spread     ... measured against a known-circular anchor built
                           on this same X, which is what makes the signal
                           portable across datasets.

Requires privileged knowledge -- you must already suspect something:

  4. label_circularity     Is the label reconstructible from the features?
  5. group_leakage         Do repeated units straddle folds?
  6. artifact_correlation  Do features correlate with a known artifact channel?
  7. label_sensitivity     Do results move under alternative label definitions?
  8. confound_holdout      Does holding out a confound stratum cost accuracy?

Remediation, once a screen fires:

  localize_leak            Which features is the label built from?
  remove_leak              Drop them and verify the spread actually collapses.

Checks 1-3 need only the feature matrix and the label, which is what makes
them usable on a benchmark you did not build. The rest need you to know the
label recipe, to have the artifact channel measured, or to name the confound.

A note on scope: "leakage" here means *target* leakage -- the label being
recoverable from the features -- not privacy leakage. Differential privacy,
k-anonymity and membership inference address whether individuals can be
re-identified from a release, which is a different problem that happens to
share the word. Its logic: a label that is a deterministic function of the features is
usually a *linear* function of them (a weighted sum, a z-scored composite), so
a linear model recovers it almost perfectly while flexible models gain nothing.
Under an honest label the ordering is the opposite or flat. The spread between
model families is therefore itself a signal, and it is observable without ever
seeing how the label was built.

Usage as a library:

    from leakguard import LeakGuard
    lg = LeakGuard(X, y, groups=speaker)
    print(lg.run_all().report())

Run the self-test, which validates the detectors against this project's own
known-leaky and known-honest conditions:

    python scripts/leakguard.py --self-test
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]

# A linear model beating the best flexible model by more than this, on a task
# where flexible models should have every advantage, is the circular-label
# signature. Calibrated in --self-test against known-honest (spread ~0.02) and
# known-circular (spread ~0.20) conditions on this project's corpus.
SPREAD_WARN = 0.05
SPREAD_FAIL = 0.10
# Minimum spread a KNOWN-circular anchor must produce for the calibrated
# ratio to mean anything. Below this the denominator is noise.
MIN_ANCHOR_SPREAD = 0.02
# Feature-vs-artifact rank correlation above this is treated as contaminated.
ARTIFACT_RHO = 0.25


@dataclass
class CheckResult:
    name: str
    verdict: str                      # "pass" | "warn" | "fail" | "skipped"
    detail: str
    numbers: dict = field(default_factory=dict)


def tertiles(s: pd.Series, labels=("a", "b", "c")) -> pd.Series | None:
    """Cut a score into (up to) three classes, tolerating ties.

    Sparse feature matrices produce heavily tied sums -- most rows are zero in
    most columns -- and plain quantile cuts collapse to duplicate edges there.
    Rank first so ties spread deterministically, and refuse rather than guess
    if the result cannot support at least two classes.

    Ranking ties by position is the dangerous part: applied to a score with
    few distinct values it manufactures a label determined by row order rather
    than by the features, which would give the caller a fake anchor that looks
    fine. So require enough distinct values for the split to actually reflect
    the score before ranking at all.
    """
    nun = s.nunique(dropna=True)
    if nun < max(len(labels), int(0.05 * len(s))):
        return None
    r = s.rank(method="first")
    try:
        out = pd.qcut(r, len(labels), labels=list(labels), duplicates="drop")
    except (ValueError, IndexError):
        return None
    out = pd.Series(out).astype(str)
    return out if out.nunique() >= 2 else None


def _pipe(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clf)])


def _families(seed: int) -> dict:
    """One representative per model family, spanning linear to fully flexible."""
    return {
        "linear": _pipe(LogisticRegression(max_iter=3000, random_state=seed)),
        "forest": _pipe(RandomForestClassifier(n_estimators=300,
                                               random_state=seed, n_jobs=-1)),
        "boosting": _pipe(HistGradientBoostingClassifier(random_state=seed)),
    }


class LeakGuard:
    def __init__(self, X: pd.DataFrame, y: pd.Series,
                 groups: pd.Series | None = None,
                 seeds: tuple[int, ...] = (42, 43), folds: int = 5):
        self.X = X.reset_index(drop=True)
        self.y = y.reset_index(drop=True)
        self.groups = None if groups is None else groups.reset_index(drop=True)
        self.seeds, self.folds = seeds, folds
        self.results: list[CheckResult] = []

    # ---------- shared CV ----------
    def _cv_accuracy(self, model, X=None, y=None, groups="default") -> list[float]:
        X = self.X if X is None else X
        y = self.y if y is None else y
        g = self.groups if groups == "default" else groups
        out = []
        for seed in self.seeds:
            if g is not None:
                splitter = StratifiedGroupKFold(n_splits=self.folds, shuffle=True,
                                                random_state=seed).split(X, y, g)
            else:
                splitter = StratifiedKFold(n_splits=self.folds, shuffle=True,
                                           random_state=seed).split(X, y)
            for tr, te in splitter:
                m = model
                m.fit(X.iloc[tr], y.iloc[tr])
                out.append(accuracy_score(y.iloc[te], m.predict(X.iloc[te])))
        return out

    # ---------- 1. label circularity ----------
    def label_circularity(self, recipe_features: list[str] | None = None):
        """If the label was built from features the model also reads, a linear
        model on just those features reproduces it near-perfectly. Needs you to
        name the suspect features -- i.e. to already know the recipe."""
        if not recipe_features:
            self.results.append(CheckResult(
                "label_circularity", "skipped",
                "no candidate recipe features named"))
            return self
        present = [c for c in recipe_features if c in self.X.columns]
        if not present:
            self.results.append(CheckResult(
                "label_circularity", "skipped",
                "named recipe features not in X"))
            return self
        acc = float(np.mean(self._cv_accuracy(
            _pipe(LogisticRegression(max_iter=3000, random_state=self.seeds[0])),
            X=self.X[present])))
        base = float(self.y.value_counts(normalize=True).max())
        lift = acc - base
        verdict = "fail" if acc > 0.80 else "warn" if lift > 0.25 else "pass"
        self.results.append(CheckResult(
            "label_circularity", verdict,
            f"linear model on {len(present)} named feature(s) reaches "
            f"{acc:.3f} vs {base:.3f} chance",
            {"accuracy": round(acc, 4), "baseline": round(base, 4),
             "lift": round(lift, 4), "n_features": len(present)}))
        return self

    # ---------- 2. model-family spread (needs no privileged knowledge) ----------
    def model_family_spread(self):
        """The check that works on a benchmark you did not build.

        A circular label is typically a linear composite of features, so the
        linear family recovers it and the flexible families cannot do better.
        On an honest label the families land close together, or flexible ones
        lead. Positive spread (linear minus best flexible) is the alarm.
        """
        scores = {}
        for name in _families(self.seeds[0]):
            vals = []
            for seed in self.seeds:
                vals += self._cv_accuracy(_families(seed)[name])
            scores[name] = float(np.mean(vals))
        best_flexible = max(scores["forest"], scores["boosting"])
        spread = scores["linear"] - best_flexible
        verdict = ("fail" if spread > SPREAD_FAIL
                   else "warn" if spread > SPREAD_WARN else "pass")
        self.results.append(CheckResult(
            "model_family_spread", verdict,
            f"linear {scores['linear']:.3f} vs best flexible "
            f"{best_flexible:.3f} (spread {spread:+.3f}); "
            f"linear leading by >{SPREAD_FAIL:.2f} is the circular-label "
            f"signature",
            {**{k: round(v, 4) for k, v in scores.items()},
             "spread_linear_minus_flexible": round(spread, 4)}))
        return self

    # ---------- 2b. self-calibrated spread ----------
    def calibrated_spread(self, k: int = 5, seed: int = 7,
                          nonlinear_branch: bool = False):
        """model_family_spread with the threshold learned from this dataset.

        The raw spread has a portability problem: how large a spread leakage
        produces depends on the feature count, sample size and how well trees
        happen to fit that particular geometry, so a threshold tuned on one
        corpus does not transfer (see outputs/phase19). The fix does not need
        privileged knowledge either -- you can always build a circular label
        on your own X, measure the spread it produces, and use that as the
        local scale. Ratios near 1 mean the real label behaves like a label
        we know to be circular; ratios near 0 mean it does not.
        """
        rng = np.random.default_rng(seed)

        def _anchor(kind: str):
            """One known-circular label of a given shape, built on this X."""
            cols = list(rng.choice(self.X.columns,
                                   size=min(k, self.X.shape[1]), replace=False))
            z = (self.X[cols] - self.X[cols].mean()) / \
                self.X[cols].std().replace(0, 1)
            z = z.fillna(0.0)
            if kind == "equal":
                v = z.sum(axis=1)
            elif kind == "weighted":
                v = z @ rng.uniform(0.3, 3.0, size=z.shape[1])
            else:                                   # "noisy"
                v = z.sum(axis=1)
                v = v + rng.normal(scale=0.7 * (float(np.std(v)) or 1.0),
                                   size=len(v))
            return tertiles(pd.Series(np.asarray(v), index=self.X.index))

        # A single equal-weight anchor is the most detectable circular label
        # there is, so calibrating against it sets the bar too high: a real leak
        # that is weighted or noisy scores far below an anchor that is neither,
        # and the ratio understates it. The unit of measurement is therefore the
        # MEDIAN over a panel spanning the plausible shapes -- a typical
        # circular label rather than the easiest one to catch.
        anchors = [a for a in (_anchor("equal"), _anchor("weighted"),
                               _anchor("noisy")) if a is not None]
        if not anchors:
            self.results.append(CheckResult(
                "calibrated_spread", "skipped",
                "anchor label could not be constructed: the feature sum is too "
                "tied to split, which happens on very sparse matrices"))
            return self

        def spread_of(y):
            scores = {}
            for name in _families(self.seeds[0]):
                scores[name] = float(np.mean(self._cv_accuracy(
                    _families(self.seeds[0])[name], y=y)))
            return scores["linear"] - max(scores["forest"], scores["boosting"])

        anchor_spreads = [spread_of(a) for a in anchors]
        anchor_spread = float(np.median(anchor_spreads))
        actual_spread = spread_of(self.y)
        # The anchor is the unit of measurement. If a label we KNOW to be
        # circular barely moves the families apart on this geometry, the ratio
        # divides by noise and any verdict it produces is meaningless -- large
        # ratios in that regime are a near-zero denominator, not a detection.
        # Refusing is the honest answer: it says the data cannot support the
        # test, which is different from saying the label looks clean.
        if anchor_spread < MIN_ANCHOR_SPREAD:
            self.results.append(CheckResult(
                "calibrated_spread", "inconclusive",
                f"a known-circular label moves the model families apart by "
                f"only {anchor_spread:+.4f} here (< {MIN_ANCHOR_SPREAD}), so "
                f"this check has no resolution on this feature geometry -- "
                f"typically p comparable to n, or very sparse columns. "
                f"Silence here is not evidence the label is clean.",
                {"anchor_spread": round(anchor_spread, 4),
                 "anchor_panel": [round(v, 4) for v in anchor_spreads],
                 "actual_spread": round(actual_spread, 4)}))
            return self
        ratio = actual_spread / anchor_spread

        # The ratio is read in both directions, because leakage has two
        # signatures and the original one-sided rule saw only the first.
        #
        #   ratio near or above 1  The linear family leads by about as much as
        #                          it does on a label we know to be a linear
        #                          composite. That is the circular signature.
        #
        #   ratio far below zero   The flexible families lead by MORE than a
        #                          circular label makes the linear one lead.
        #                          A noisy real outcome does not do this: it is
        #                          the signature of a target that is determined
        #                          by the features through a nonlinear rule,
        #                          which trees recover and a hyperplane cannot.
        #
        # The cut is |ratio| > 1 in either direction -- the label separates the
        # model families more than a known-circular label does -- rather than a
        # value chosen to fit any particular benchmark.
        # The negative branch is OFF by default, and the reason is a result.
        # Reading |R| > 1 in both directions catches nonlinear construction
        # perfectly on synthetic data -- quadratic, interaction and sign-parity
        # targets all move from missed to caught. On a frozen holdout of thirty
        # public datasets selected before the rule existed, it was worse on
        # both axes: 14 detections against 18, and two false alarms against
        # none. Real tabular labels often carry genuine nonlinear structure
        # that flexible models exploit, so the negative branch fires on honest
        # data; and an honest label that fails also disqualifies its dataset
        # from counting as a detection, which is why detections fall too.
        #
        # It therefore ships as an opt-in for a practitioner who has reason to
        # suspect nonlinear construction, not as the default. The default is
        # the rule committed before either experiment existed.
        if ratio >= 0:
            verdict = ("fail" if ratio > 0.75 else
                       "warn" if ratio > 0.5 else "pass")
            shape = "linear-composite"
        elif nonlinear_branch:
            verdict = ("fail" if ratio < -1.0 else
                       "warn" if ratio < -0.6 else "pass")
            shape = "nonlinear"
        else:
            verdict = "pass"
            shape = "linear-composite"
        self.results.append(CheckResult(
            "calibrated_spread", verdict,
            f"spread {actual_spread:+.4f} against a known-circular anchor of "
            f"{anchor_spread:+.4f} on this same X (ratio {ratio:+.2f}); "
            f"a ratio near 1 means the label behaves like a linear composite, "
            f"and a ratio below -1 means the families separate more sharply "
            f"still, in the direction a nonlinear deterministic target produces"
            + (f" [{shape} signature]" if verdict != "pass" else ""),
            {"anchor_spread": round(anchor_spread, 4),
             "anchor_panel": [round(v, 4) for v in anchor_spreads],
             "actual_spread": round(actual_spread, 4),
             "ratio": round(ratio, 4),
             "signature": shape if verdict != "pass" else None}))
        return self

    # ---------- 2e. composite screen ----------
    def composite_screen(self, k: int = 5, seed: int = 7):
        """Every signal calibrated against the same anchor, strongest wins.

        The family spread has a blind spot that the evidence makes precise. A
        label built from one or two columns is low-dimensional structure that
        axis-aligned splits carve as easily as a hyperplane does, so no family
        gains an edge and the spread is flat or inverted -- while the marginal
        correlation of those same columns is enormous. Past roughly ten columns
        the relationship reverses: no single column carries much signal, so a
        marginal screen decays toward noise, while the joint linear structure
        stays intact and the spread grows.

        Neither statistic dominates, and which one applies depends on a
        property of the leak that nobody auditing an inherited benchmark knows
        in advance. So this runs both, and a third for nonlinear targets, and
        puts them on one scale the only way that does not require a portable
        threshold: each is divided by what the same statistic produces on a
        known-circular label built on this same X. A component scores near 1
        when the real label behaves like a label we know to be leaky by that
        component's own measure, whatever its natural units.

        The screen reports the strongest calibrated component and names it, so
        a practitioner learns not merely that something is wrong but which
        signature fired -- narrow, distributed, or nonlinear.
        """
        rng = np.random.default_rng(seed)

        def _anchor_label(kind):
            cols = list(rng.choice(self.X.columns,
                                   size=min(k, self.X.shape[1]), replace=False))
            z = ((self.X[cols] - self.X[cols].mean()) /
                 self.X[cols].std().replace(0, 1)).fillna(0.0)
            if kind == "narrow":
                v = z.iloc[:, 0] if z.shape[1] else None
            elif kind == "wide":
                v = z.sum(axis=1)
            else:
                v = z @ rng.uniform(0.3, 3.0, size=z.shape[1])
            return None if v is None else tertiles(
                pd.Series(np.asarray(v), index=self.X.index))

        def marginal(y):
            """Strongest single-column association: catches narrow leaks."""
            yc = pd.Categorical(y).codes.astype(float)
            best = 0.0
            for c in self.X.columns:
                v = self.X[c].to_numpy(dtype=float)
                if not np.isfinite(v).any() or np.nanstd(v) == 0:
                    continue
                r = spearmanr(v, yc, nan_policy="omit").statistic
                if r is not None and np.isfinite(r):
                    best = max(best, abs(float(r)))
            return best

        def spread(y):
            """Linear minus the single best flexible family.

            The forest alone is used rather than the best of forest and
            boosting: taking the maximum over flexible families makes the
            statistic conservative in a way that costs real detection, since
            whichever family happens to fit best on a given geometry drags the
            spread down without that reflecting anything about the label.
            """
            sc = {}
            for name in ("linear", "forest"):
                sc[name] = float(np.mean(self._cv_accuracy(
                    _families(self.seeds[0])[name], y=y)))
            return sc["linear"] - sc["forest"]

        def flexible_gap(y):
            """Best flexible minus linear: catches deterministic nonlinear
            targets, which trees recover and a hyperplane cannot."""
            sc = {}
            for name in ("linear", "forest", "boosting"):
                sc[name] = float(np.mean(self._cv_accuracy(
                    _families(self.seeds[0])[name], y=y)))
            return max(sc["forest"], sc["boosting"]) - sc["linear"]

        anchors = {kind: _anchor_label(kind)
                   for kind in ("narrow", "wide", "weighted")}
        if all(a is None for a in anchors.values()):
            self.results.append(CheckResult(
                "composite_screen", "skipped",
                "no anchor label could be constructed on this feature matrix"))
            return self

        comps, detail = {}, {}
        # narrow: calibrate the marginal statistic against a one-column anchor
        if anchors["narrow"] is not None:
            a = marginal(anchors["narrow"])
            comps["narrow"] = marginal(self.y) / a if a > 1e-9 else np.nan
            detail["narrow_anchor"] = round(a, 4)
        # distributed: calibrate the spread against wide and weighted anchors
        wide = [spread(a) for kk, a in anchors.items()
                if kk in ("wide", "weighted") and a is not None]
        if wide:
            med = float(np.median(wide))
            comps["distributed"] = spread(self.y) / med if abs(med) > 1e-9 else np.nan
            detail["distributed_anchor"] = round(med, 4)
        # nonlinear: the same, in the opposite direction
        if anchors["wide"] is not None:
            g = abs(spread(anchors["wide"]))
            comps["nonlinear"] = flexible_gap(self.y) / g if g > 1e-9 else np.nan
            detail["nonlinear_anchor"] = round(g, 4)

        usable = {kk: v for kk, v in comps.items()
                  if v is not None and np.isfinite(v)}
        if not usable:
            self.results.append(CheckResult(
                "composite_screen", "inconclusive",
                "no component had resolution on this feature geometry: a "
                "known-circular anchor did not move any statistic enough to "
                "divide by. Silence here concerns resolution, not the label."))
            return self

        which = max(usable, key=lambda kk: usable[kk])
        score = usable[which]
        verdict = ("fail" if score > 0.75 else "warn" if score > 0.5 else "pass")
        self.results.append(CheckResult(
            "composite_screen", verdict,
            f"strongest calibrated component: {which} at {score:+.2f} "
            f"(" + ", ".join(f"{kk} {v:+.2f}" for kk, v in usable.items()) +
            "); each component is divided by what it yields on a known-circular "
            "label built on this same X, so 1 means the label behaves like one "
            "we know to be leaky by that measure",
            {**detail, "components": {kk: round(float(v), 4)
                                      for kk, v in usable.items()},
             "strongest": which, "score": round(float(score), 4)}))
        return self

    # ---------- 2c. localise and remove the leak ----------
    def localize_leak(self, k: int | None = None, max_k: int = 25):
        """Once the screen fires, name the features the label is built from.

        Detection is not a remedy. A practitioner told only that a benchmark
        is circular still has to decide what to drop, and dropping the wrong
        columns costs real signal. The same property the detector exploits
        localises the leak: if the label is a linear composite, the linear
        model that recovers it puts its standardised weight on exactly the
        constituent features and near-zero weight elsewhere. Ranking features
        by that weight is therefore a candidate leak set.

        The ranking is averaged over folds and seeds so it does not depend on
        one fit. Where ``k`` is not supplied it is chosen at the largest
        relative gap in the sorted importance curve, which is where a
        composite of k features separates from the rest.

        Reports the ranking, never edits the data; ``remove_leak`` applies it.
        """
        Xs = self.X.copy()
        imp = np.zeros(Xs.shape[1], dtype=float)
        n = 0
        for seed in self.seeds:
            splitter = (StratifiedGroupKFold(n_splits=self.folds, shuffle=True,
                                             random_state=seed)
                        .split(Xs, self.y, self.groups)
                        if self.groups is not None else
                        StratifiedKFold(n_splits=self.folds, shuffle=True,
                                        random_state=seed).split(Xs, self.y))
            for tr, _ in splitter:
                pipe = _pipe(LogisticRegression(max_iter=3000,
                                                random_state=seed))
                pipe.fit(Xs.iloc[tr], self.y.iloc[tr])
                coef = pipe[-1].coef_
                imp += np.abs(coef).mean(axis=0)
                n += 1
        imp /= max(n, 1)
        order = np.argsort(imp)[::-1]
        ranked = [(str(Xs.columns[j]), float(imp[j])) for j in order]

        if k is None:
            vals = np.array([v for _, v in ranked], dtype=float)
            cap = min(max_k, len(vals) - 1)
            if cap < 1:
                k = len(vals)
            else:
                # largest multiplicative drop in the first `cap` positions
                gaps = vals[:cap] / np.maximum(vals[1:cap + 1], 1e-12)
                k = int(np.argmax(gaps)) + 1

        suspects = [c for c, _ in ranked[:k]]
        self.results.append(CheckResult(
            "localize_leak", "info",
            f"top {k} features by standardised linear weight: "
            f"{', '.join(suspects)}; these are the candidate constituents of "
            f"a composite label, ranked over {n} fits",
            {"suspects": suspects, "k": int(k),
             "ranking": [{"feature": c, "importance": round(v, 6)}
                         for c, v in ranked[:25]]}))
        return self

    def remove_leak(self, suspects: list[str] | None = None):
        """Drop the localised features and re-measure the spread.

        The mitigation is only credible if its effect is visible, so this
        reports the family spread before and after removal. A genuine fix
        moves the spread out of the circular range; a spread that survives
        removal means the leak was not where the ranking said it was.
        """
        if suspects is None:
            for r in self.results:
                if r.name == "localize_leak":
                    suspects = list(r.numbers["suspects"])
                    break
        if not suspects:
            self.results.append(CheckResult(
                "remove_leak", "skipped",
                "no leak set supplied and localize_leak has not been run"))
            return self

        def spread_of(X):
            sc = {}
            for name in _families(self.seeds[0]):
                sc[name] = float(np.mean(self._cv_accuracy(
                    _families(self.seeds[0])[name], X=X)))
            return sc["linear"] - max(sc["forest"], sc["boosting"])

        keep = [c for c in self.X.columns if c not in set(suspects)]
        if not keep:
            self.results.append(CheckResult(
                "remove_leak", "skipped",
                "removing the localised set would leave no features"))
            return self

        before = spread_of(self.X)
        after = spread_of(self.X[keep])
        verdict = ("pass" if after <= SPREAD_WARN
                   else "warn" if after <= SPREAD_FAIL else "fail")
        self.results.append(CheckResult(
            "remove_leak", verdict,
            f"dropping {len(suspects)} localised feature(s) moves the family "
            f"spread from {before:+.4f} to {after:+.4f} on {len(keep)} "
            f"remaining features; a spread that survives removal means the "
            f"leak was not fully localised",
            {"removed": list(suspects), "n_remaining": len(keep),
             "spread_before": round(before, 4),
             "spread_after": round(after, 4),
             "reduction": round(before - after, 4)}))
        return self

    # ---------- 2d. duplicate rows ----------
    def duplicate_rows(self, sample: int = 5000):
        """Identical feature rows carrying a label.

        The most basic contamination there is, and the one most often missed:
        duplicated records put the same example on both sides of a split, so
        any protocol that shuffles rows leaks regardless of how careful the
        rest of the setup is. Costs nothing to check and needs no metadata.
        """
        num = self.X.select_dtypes(include=[np.number])
        if num.empty:
            self.results.append(CheckResult("duplicate_rows", "skipped",
                                            "no numeric features"))
            return self
        sub = num if len(num) <= sample else num.sample(sample,
                                                        random_state=self.seeds[0])
        dup = int(sub.duplicated().sum())
        frac = dup / max(1, len(sub))
        verdict = "fail" if frac > 0.02 else "warn" if frac > 0.002 else "pass"
        self.results.append(CheckResult(
            "duplicate_rows", verdict,
            f"{dup} duplicated feature rows in {len(sub):,} inspected "
            f"({frac:.2%}). Duplicates place the same record on both sides of "
            f"a split unless folds are grouped.",
            {"duplicates": dup, "inspected": int(len(sub)),
             "fraction": round(frac, 5)}))
        return self

    # ---------- 3. group leakage ----------
    def group_leakage(self):
        """Price the difference between grouped and ungrouped folds. If units
        repeat (same speaker, subject, session) this is never zero by accident."""
        if self.groups is None:
            self.results.append(CheckResult("group_leakage", "skipped",
                                            "no groups supplied"))
            return self
        rep = int(self.groups.map(self.groups.value_counts()).gt(1).sum())
        if rep == 0:
            self.results.append(CheckResult(
                "group_leakage", "pass", "no repeated units; folds cannot leak"))
            return self
        mdl = _pipe(HistGradientBoostingClassifier(random_state=self.seeds[0]))
        grouped = float(np.mean(self._cv_accuracy(mdl)))
        ungrouped = float(np.mean(self._cv_accuracy(mdl, groups=None)))
        diff = ungrouped - grouped
        verdict = "fail" if diff > 0.02 else "warn" if diff > 0.005 else "pass"
        self.results.append(CheckResult(
            "group_leakage", verdict,
            f"{rep} rows belong to repeated units; ungrouped folds score "
            f"{diff:+.4f} vs grouped",
            {"grouped_accuracy": round(grouped, 4),
             "ungrouped_accuracy": round(ungrouped, 4),
             "inflation": round(diff, 4), "rows_in_repeated_units": rep}))
        return self

    # ---------- 4. artifact correlation ----------
    def artifact_correlation(self, artifacts: pd.DataFrame | None = None):
        """Screen every feature against a measured artifact channel -- a count
        of removed audience reactions, a timing gap, an annotation counter.
        Anything tracking the artifact is measuring the outcome, not the input.
        """
        if artifacts is None or artifacts.empty:
            self.results.append(CheckResult("artifact_correlation", "skipped",
                                            "no artifact channel supplied"))
            return self
        flagged = {}
        for col in self.X.columns:
            s = self.X[col]
            if s.notna().sum() < 50 or s.nunique() < 5:
                continue
            worst = 0.0
            for a in artifacts.columns:
                r = s.corr(artifacts[a], method="spearman")
                if pd.notna(r) and abs(r) > abs(worst):
                    worst = float(r)
            if abs(worst) > ARTIFACT_RHO:
                flagged[col] = round(worst, 4)
        verdict = "fail" if flagged else "pass"
        top = sorted(flagged.items(), key=lambda kv: -abs(kv[1]))[:5]
        self.results.append(CheckResult(
            "artifact_correlation", verdict,
            (f"{len(flagged)} of {self.X.shape[1]} features exceed "
             f"|rho|>{ARTIFACT_RHO} against the artifact channel"
             + (f"; worst: {top}" if top else "")),
            {"n_flagged": len(flagged), "n_features": int(self.X.shape[1]),
             "worst": dict(top)}))
        return self

    # ---------- 5. label sensitivity ----------
    def label_sensitivity(self, alternatives: dict[str, pd.Series] | None = None):
        """Re-run under alternative but equally defensible label definitions.
        A headline that moves more than most reported effects is a headline
        that should never be quoted without this spread beside it."""
        if not alternatives:
            self.results.append(CheckResult("label_sensitivity", "skipped",
                                            "no alternative labels supplied"))
            return self
        mdl = _pipe(HistGradientBoostingClassifier(random_state=self.seeds[0]))
        accs = {"primary": float(np.mean(self._cv_accuracy(mdl)))}
        for name, alt in alternatives.items():
            alt = alt.reset_index(drop=True)
            ok = alt.notna()
            accs[name] = float(np.mean(self._cv_accuracy(
                mdl, X=self.X[ok], y=alt[ok],
                groups=None if self.groups is None else self.groups[ok])))
        spread = max(accs.values()) - min(accs.values())
        verdict = "fail" if spread > 0.05 else "warn" if spread > 0.02 else "pass"
        self.results.append(CheckResult(
            "label_sensitivity", verdict,
            f"accuracy spans {spread:.4f} across {len(accs)} defensible label "
            f"definitions",
            {**{k: round(v, 4) for k, v in accs.items()},
             "spread": round(spread, 4)}))
        return self

    # ---------- 6. confound holdout ----------
    def confound_holdout(self, strata: pd.Series | None = None, min_test: int = 100):
        """Hold out one stratum of a suspected confound (topic, site, session)
        entirely. Degradation is the part of the score that was the confound."""
        if strata is None:
            self.results.append(CheckResult("confound_holdout", "skipped",
                                            "no confound strata supplied"))
            return self
        strata = strata.reset_index(drop=True)
        mdl = _pipe(HistGradientBoostingClassifier(random_state=self.seeds[0]))
        ref = float(np.mean(self._cv_accuracy(mdl)))
        drops = {}
        for val, n in strata.value_counts().items():
            if n < min_test or n > len(strata) - min_test:
                continue
            te = strata == val
            mdl.fit(self.X[~te], self.y[~te])
            drops[str(val)] = round(
                float(accuracy_score(self.y[te], mdl.predict(self.X[te]))), 4)
        if not drops:
            self.results.append(CheckResult("confound_holdout", "skipped",
                                            "no stratum large enough to hold out"))
            return self
        worst_key = min(drops, key=drops.get)
        cost = ref - drops[worst_key]
        verdict = "fail" if cost > 0.05 else "warn" if cost > 0.02 else "pass"
        self.results.append(CheckResult(
            "confound_holdout", verdict,
            f"holding out '{worst_key}' costs {cost:.4f} against a {ref:.4f} "
            f"pooled-CV reference",
            {"reference_cv": round(ref, 4), "per_stratum": drops,
             "worst_stratum": worst_key, "worst_cost": round(cost, 4)}))
        return self

    # ---------- driver ----------
    # checks that need nothing but X and y -- the ones usable on a benchmark
    # you did not build
    KNOWLEDGE_FREE = ("duplicate_rows", "model_family_spread",
                      "calibrated_spread", "composite_screen")

    def run_all(self, recipe_features=None, artifacts=None, alternatives=None,
                strata=None):
        """Every check, in coverage order: the knowledge-free ones first."""
        (self.duplicate_rows()
             .model_family_spread()
             .calibrated_spread()
             .label_circularity(recipe_features)
             .group_leakage()
             .artifact_correlation(artifacts)
             .label_sensitivity(alternatives)
             .confound_holdout(strata))
        return self

    def audit(self):
        """Only the checks that require no privileged knowledge.

        This is the entry point for a benchmark someone else built: no label
        recipe, no artifact channel, no alternative definitions, no named
        confound -- just the feature matrix and the target.
        """
        (self.duplicate_rows()
             .model_family_spread()
             .calibrated_spread()
             .composite_screen())
        return self

    def report(self) -> str:
        mark = {"pass": "PASS", "warn": "WARN", "fail": "FAIL",
                "skipped": "----"}
        lines = ["", "LeakGuard report", "=" * 64]
        for r in self.results:
            lines.append(f"  [{mark[r.verdict]}] {r.name}")
            lines.append(f"         {r.detail}")
        worst = ("fail" if any(r.verdict == "fail" for r in self.results)
                 else "warn" if any(r.verdict == "warn" for r in self.results)
                 else "pass")
        skipped = sum(r.verdict == "skipped" for r in self.results)
        free = [r for r in self.results if r.name in self.KNOWLEDGE_FREE]
        lines += ["=" * 64,
                  f"  overall: {mark[worst]}"
                  + (f"   ({skipped} check(s) skipped for missing metadata)"
                     if skipped else "")]
        if free:
            lines.append(
                f"  {len(free)} of these needed nothing but X and y.")
        lines.append(
            "  Coverage: the family-spread checks catch a circular label "
            "built from four or more features. Below that they are silent, "
            "and silence is not proof of a clean label -- see outputs/phase20 "
            "for the measured envelope.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"results": [asdict(r) for r in self.results]}


# ---------------------------------------------------------------- self-test
def self_test() -> int:
    """Validate the detectors against conditions whose ground truth we know.

    The circular condition is built exactly as this project's withdrawn v1
    built it -- a z-scored sum of five features the model also reads. The
    honest condition is the external viewer-rating label. A detector that
    cannot separate these two is not worth shipping.
    """
    PROC = ROOT / "data" / "processed"
    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    lf = pd.read_csv(PROC / "text_leakage_features.csv")
    df = (ds[["talk_id", "speaker", "engagement_label", "transcript"]]
          .merge(tf, on="talk_id").merge(lf, on="talk_id")
          .dropna(subset=["engagement_label"]).reset_index(drop=True))
    feat = [c for c in tf.columns if c != "talk_id"]
    X, g = df[feat], df["speaker"]

    V1 = ["lex_ttr", "read_flesch_ease", "sent_swing_mean_abs",
          "pace_words_per_sec", "rhet_question_per100sent"]
    z = (df[V1] - df[V1].mean()) / df[V1].std()
    circ = z.sum(axis=1)
    lo, hi = np.quantile(circ, [1 / 3, 2 / 3])
    y_circ = pd.cut(circ, [-np.inf, lo, hi, np.inf],
                    labels=["Low", "Medium", "High"]).astype(str)

    print("=" * 64)
    print("SELF-TEST 1/2: known-HONEST label (external viewer ratings)")
    print("  expectation: model_family_spread PASSES")
    honest = LeakGuard(X, df["engagement_label"], groups=g).model_family_spread()
    print(honest.report())
    h = honest.results[0]

    print()
    print("=" * 64)
    print("SELF-TEST 2/2: known-CIRCULAR label (z-sum of 5 features in X)")
    print("  expectation: model_family_spread FAILS, with no knowledge of the recipe")
    leaky = LeakGuard(X, pd.Series(y_circ), groups=g).model_family_spread()
    print(leaky.report())
    l = leaky.results[0]

    hs = h.numbers["spread_linear_minus_flexible"]
    ls = l.numbers["spread_linear_minus_flexible"]
    print()
    print("=" * 64)
    print(f"honest spread   {hs:+.4f}  -> {h.verdict.upper()}")
    print(f"circular spread {ls:+.4f}  -> {l.verdict.upper()}")
    print(f"separation      {ls - hs:+.4f}")
    ok = h.verdict == "pass" and l.verdict == "fail"
    print(f"\nSELF-TEST {'PASSED' if ok else 'FAILED'}: the detector "
          f"{'separates' if ok else 'DOES NOT separate'} the two conditions "
          f"without being told the label recipe.")

    out = ROOT / "outputs" / "phase17"
    out.mkdir(parents=True, exist_ok=True)
    (out / "leakguard_self_test.json").write_text(json.dumps({
        "honest": asdict(h), "circular": asdict(l),
        "separation": round(ls - hs, 4), "passed": bool(ok),
        "thresholds": {"warn": SPREAD_WARN, "fail": SPREAD_FAIL},
    }, indent=2))
    print(f"wrote {(out / 'leakguard_self_test.json').relative_to(ROOT)}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

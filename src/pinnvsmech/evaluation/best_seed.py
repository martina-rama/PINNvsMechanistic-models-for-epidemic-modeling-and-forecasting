"""
Choice of the best PINN run (seed) among the independent runs of notebooks 03 and 04.

Every seed has its own chains and forecasts (`posteriors/pinn/<case>/seed_<seed>/forecast_h<H>/forecast_results.pickle`).
The seeds are ranked by the score of the FIT: for every rolling window t0 the forecast file contains the weeks of the
window of observations (t <= t0), which are compared with the observations; no future week is used. The score of a seed
is the mean over the windows of the score of the fit of the window.

Two ways to choose the best run:

- one seed for the whole case: `rank_seeds` (mean of the score of the fit over the windows);
- one seed for every week (rolling window t0): `window_scores` and `best_seed_per_week` choose, for every window, the
  seed with the lowest score of the fit, and `assemble_best_run` puts the chains, the posterior samples and the
  forecasts of those windows together in the folder `best_WIS/`. This is the run used in the paper.

Criteria: "WIS" (weighted interval score of the quantiles) or "wMAPE" (of the median). The score of a window uses the
harmonic weights on its weeks (more weight to the most recent ones) when the likelihood of the case uses them
(`case.weight`), as in the inference: weighted for the synthetic scenarios and for the real case with the look-back on
all the history, not weighted for the real case with look-back 5 weeks. The best seed is the one with the lowest score.
"""

import json
import pickle
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from pinnvsmech.evaluation.forecast_validation import wis_error, wmape_error

CRITERIA = ("WIS", "wMAPE")
BEST_SEED_FILE = "best_seed.json"
BEST_DIR = "best_WIS"   # folder of the best run inside `posteriors/pinn/<case>/` (same files as `seed_<seed>/`)


def list_seeds(case_dir):
    """Seeds with a run folder `seed_<seed>` in `case_dir` (sorted)."""
    case_dir = Path(case_dir)
    seeds = []
    for p in case_dir.glob("seed_*"):
        m = re.fullmatch(r"seed_(\d+)", p.name)
        if m and p.is_dir():
            seeds.append(int(m.group(1)))
    return sorted(seeds)


def fit_score_window(entry, obs, criterion="WIS", weighted=False):
    """
    Score of the fit of one window: the weeks t <= t0 of the forecast compared with the observations.

    Parameters
    ----------
    entry : dict
        Entry of `forecast_results` (needs `t0` and `quantiles`, which must include the fit: notebook 04 with `fit=True`).
    obs : array-like
        Observed series of the whole period, indexed by the absolute week.
    """
    q = entry["quantiles"]
    t0 = int(entry["t0"])
    rows = q[(q["t"] <= t0) & (q["t"] < len(obs))].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"The forecast of the window t0={t0} does not include the fit (weeks t <= t0)")
    y = np.asarray(obs, dtype=float)[rows["t"].to_numpy(dtype=int)]
    if criterion == "WIS":
        return float(wis_error(y, rows, weighted=weighted))
    if criterion == "wMAPE":
        return float(wmape_error(y, rows["q50"].to_numpy(), weighted=weighted))
    raise ValueError(f"criterion must be one of {CRITERIA}")


def fit_score_seed(forecasts, obs, windows, criterion="WIS", weighted=False):
    """
    Score of the fit of one seed: mean over the windows `windows` (values of t0) of `fit_score_window`.

    Returns
    -------
    (mean score, DataFrame with the score of every window: t0, score)
    """
    scores = []
    for entry in forecasts.values():
        t0 = int(entry["t0"])
        if t0 in windows:
            scores.append({"t0": t0, "score": fit_score_window(entry, obs, criterion, weighted)})
    if not scores:
        raise ValueError("None of the windows requested is in the forecasts")
    per_window = pd.DataFrame(scores).sort_values("t0").reset_index(drop=True)
    return float(per_window["score"].mean()), per_window


def rank_seeds(case, case_dir, horizon=4, criterion="WIS", weighted=None, seeds=None, verbose=False):
    """
    Score of the fit of every seed of `case_dir` and ranking.

    Parameters
    ----------
    case : Case
        Case of the runs (`obs`, `t0_range`, `weight`).
    case_dir : path
        `.../posteriors/pinn/<case.label>`, with the folders `seed_<seed>`.
    horizon : int
        Horizon of the forecast files to read (the fit is the same for every horizon).
    weighted : bool or None
        Harmonic weights on the weeks of every window. None: those of the likelihood of the case (`case.weight`).
    seeds : list of int, optional
        Seeds to score (default: all those in `case_dir` with the forecast file).

    Returns
    -------
    DataFrame with the columns seed, score, n_windows, sorted by score (best first).
    """
    case_dir = Path(case_dir)
    weighted = bool(case.weight) if weighted is None else bool(weighted)
    windows = set(int(t) for t in case.t0_range)
    seeds = list_seeds(case_dir) if seeds is None else list(seeds)

    records = []
    for seed in seeds:
        path = case_dir / f"seed_{seed:03d}" / f"forecast_h{horizon}" / "forecast_results.pickle"
        if not path.exists():
            if verbose:
                print(f"seed {seed}: no forecast file, skipped")
            continue
        with open(path, "rb") as f:
            forecasts = pickle.load(f)
        score, per_window = fit_score_seed(forecasts, case.obs, windows, criterion, weighted)
        records.append({"seed": seed, "score": score, "n_windows": len(per_window)})

    if not records:
        raise FileNotFoundError(f"No forecast files of horizon {horizon} in {case_dir}: run notebook 04 first")
    ranking = pd.DataFrame(records).sort_values("score").reset_index(drop=True)
    return ranking.rename(columns={"score": f"fit_{criterion}" + ("_weighted" if weighted else "")})


def save_best_seed(case_dir, ranking, criterion, weighted):
    """Write `best_seed.json` in `case_dir` with the best seed of `ranking` (first row)."""
    case_dir = Path(case_dir)
    best = ranking.iloc[0]
    info = {"seed": int(best["seed"]), "criterion": criterion, "weighted": bool(weighted),
            "score": float(best.iloc[1]), "n_seeds": int(len(ranking))}
    with open(case_dir / BEST_SEED_FILE, "w") as f:
        json.dump(info, f, indent=2)
    return info


def resolve_seed(seed, case_dir):
    """`seed` if it is an integer; if it is "best", the seed written in `case_dir/best_seed.json` (one seed for the whole case)."""
    if isinstance(seed, str) and seed == "best":
        path = Path(case_dir) / BEST_SEED_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run notebook 10 to build the folder best_{'WIS'} (or the best seed), or set the seed by hand")
        with open(path) as f:
            return int(json.load(f)["seed"])
    return int(seed)


def resolve_run_dir(run, case_dir):
    """
    Folder of the PINN run to use: `case_dir` is `.../posteriors/pinn/<case.label>`.

    - an integer `run`: the folder of that seed, `case_dir/seed_<run>` (3 digits);
    - the name of a folder of the case (e.g. "best_WIS_check", built by notebook 10 with another `OUT_NAME`): that folder;
    - "best": the folder `case_dir/best_WIS` if it exists (best seed of every week, built by notebook 10 or shipped in
      `precomputed/`), otherwise the seed written in `case_dir/best_seed.json` (one seed for the whole case).
    """
    case_dir = Path(case_dir)
    if isinstance(run, str) and run == "best":
        best_dir = case_dir / BEST_DIR
        if best_dir.is_dir():
            return best_dir
        return case_dir / f"seed_{resolve_seed('best', case_dir):03d}"
    if isinstance(run, str) and not run.isdigit():       # name of a folder of the case, e.g. "best_WIS_check"
        path = case_dir / run
    else:
        path = case_dir / f"seed_{int(run):03d}"
    if not path.is_dir():
        raise FileNotFoundError(f"{path} not found")
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Best seed for every week (rolling window)
# ---------------------------------------------------------------------------------------------------------------------

def window_scores(case_dir, obs, horizon=4, criterion="WIS", weighted=False, seeds=None, windows=None, verbose=False):
    """
    Score of the fit of every window of every seed.

    Parameters
    ----------
    case_dir : path
        `.../posteriors/pinn/<case.label>`, with the folders `seed_<seed>`.
    obs : array-like
        Observed series of the whole period, indexed by the absolute week.
    horizon : int
        Horizon of the forecast files to read (the fit is the same for every horizon).
    criterion, weighted :
        See `fit_score_window`.
    seeds : list of int, optional
        Seeds to score (default: all those in `case_dir`).
    windows : iterable of int, optional
        Values of t0 to score (default: all the windows in the forecast files).

    Returns
    -------
    DataFrame with the columns seed, t0, week (label of the window), score.
    """
    case_dir = Path(case_dir)
    seeds = list_seeds(case_dir) if seeds is None else list(seeds)
    windows = None if windows is None else set(int(t) for t in windows)

    records = []
    for seed in seeds:
        path = case_dir / f"seed_{seed:03d}" / f"forecast_h{horizon}" / "forecast_results.pickle"
        if not path.exists():
            if verbose:
                print(f"seed {seed}: no forecast file, skipped")
            continue
        with open(path, "rb") as f:
            forecasts = pickle.load(f)
        for label, entry in forecasts.items():
            t0 = int(entry["t0"])
            if windows is not None and t0 not in windows:
                continue
            records.append({"seed": seed, "t0": t0, "week": label,
                            "score": fit_score_window(entry, obs, criterion, weighted)})

    if not records:
        raise FileNotFoundError(f"No forecast files of horizon {horizon} in {case_dir}: run notebook 04 first")
    return pd.DataFrame(records).sort_values(["t0", "seed"]).reset_index(drop=True)


def best_seed_per_week(scores):
    """
    Best seed of every window: the one with the lowest score of the fit (the lowest seed number in case of a tie).

    Parameters
    ----------
    scores : DataFrame
        Output of `window_scores`.

    Returns
    -------
    DataFrame with the columns t0, week, seed, score, n_seeds (seeds compared), sorted by t0.
    """
    rows = []
    for t0, group in scores.dropna(subset=["score"]).groupby("t0"):
        group = group.sort_values("seed")
        best = group.loc[group["score"].idxmin()]
        rows.append({"t0": int(t0), "week": best["week"], "seed": int(best["seed"]),
                     "score": float(best["score"]), "n_seeds": int(len(group))})
    return pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)


def assemble_best_run(case_dir, best, out_name=BEST_DIR, overwrite=False, copy_chains=True, verbose=True):
    """
    Put together the run of the best seed of every week in the folder `case_dir/out_name` (default `best_WIS`).

    For every window t0 of `best` (output of `best_seed_per_week`) the files of the chosen seed are used:

    - `forecast_h<H>/forecast_results.pickle` and, if present, `forecast_age<a>/...`: entry of the window;
    - `mcmc_distributions.pkl`: posterior samples of the window (the keys of `save_mcmc_chain_tails`);
    - `obs=<week>.pickle`: chain of the window (if `copy_chains`).

    The result has the same files as a run `seed_<seed>`, so notebooks 07, 08 and 09 read it with `PINN_SEED = "best"`.
    The seed chosen for every week is written in `best_seed_per_week.csv`.

    Parameters
    ----------
    case_dir : path
        `.../posteriors/pinn/<case.label>`.
    best : DataFrame
        Output of `best_seed_per_week`.
    out_name : str
        Name of the output folder inside `case_dir`.
    overwrite : bool
        If False and the folder exists, FileExistsError (it is never overwritten by mistake).

    Returns
    -------
    Path of the output folder.
    """
    case_dir = Path(case_dir)
    out = case_dir / out_name
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} already exists: choose another `out_name` or set overwrite=True")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    chosen = {int(r.t0): (int(r.seed), r.week) for r in best.itertuples()}
    by_seed = {}
    for t0, (seed, _) in chosen.items():
        by_seed.setdefault(seed, set()).add(t0)
    seed_dir = lambda seed: case_dir / f"seed_{seed:03d}"

    # Forecasts (every horizon and every age class found in the seeds used)
    folders = sorted({p.name for seed in by_seed for p in seed_dir(seed).glob("forecast_*")
                      if (p / "forecast_results.pickle").exists()})
    for folder in folders:
        merged = {}
        for seed, t0s in by_seed.items():
            path = seed_dir(seed) / folder / "forecast_results.pickle"
            if not path.exists():
                continue
            with open(path, "rb") as f:
                forecasts = pickle.load(f)
            for label, entry in forecasts.items():
                if int(entry["t0"]) in t0s:
                    merged[label] = entry
        merged = dict(sorted(merged.items(), key=lambda kv: int(kv[1]["t0"])))
        (out / folder).mkdir()
        with open(out / folder / "forecast_results.pickle", "wb") as f:
            pickle.dump(merged, f)
        if verbose:
            print(f"{folder}: {len(merged)} windows")

    # Posterior samples
    per_week = {}
    fixed = None
    for seed, t0s in by_seed.items():
        path = seed_dir(seed) / "mcmc_distributions.pkl"
        if not path.exists():
            continue
        with open(path, "rb") as f:
            dist = pickle.load(f)
        if "delta_fixed" in dist:
            fixed = dist["delta_fixed"]
        keys = [k for k in dist if k.endswith("_samples")]
        for i, t0 in enumerate(dist["weeks"]):
            if int(t0) in t0s:
                per_week[int(t0)] = {k: dist[k][i] for k in keys}
    if per_week:
        weeks = sorted(per_week)
        data = {"weeks": np.array(weeks)}
        for k in per_week[weeks[0]]:
            data[k] = [per_week[t0][k] for t0 in weeks]
        if fixed is not None:
            data["delta_fixed"] = fixed
        with open(out / "mcmc_distributions.pkl", "wb") as f:
            pickle.dump(data, f)
        if verbose:
            print(f"mcmc_distributions.pkl: {len(weeks)} windows")
    elif verbose:
        print("mcmc_distributions.pkl: not found in the seeds (run notebook 03), skipped")

    # Chains of the windows
    if copy_chains:
        n = 0
        for t0, (seed, label) in chosen.items():
            src = seed_dir(seed) / f"obs={label}.pickle"
            if src.exists():
                shutil.copy2(src, out / src.name)
                n += 1
        if verbose:
            print(f"chains obs=<week>.pickle: {n} copied")

    best.to_csv(out / "best_seed_per_week.csv", index=False)
    return out


def compare_forecast_files(path_a, path_b):
    """
    Compare two `forecast_results.pickle` (same format) window by window: maximum absolute difference of the quantiles.

    Returns
    -------
    DataFrame with the columns t0, week, max_abs_diff, for the windows in both files, and the lists of the windows
    (labels) only in the first and only in the second file.
    """
    with open(path_a, "rb") as f:
        fa = pickle.load(f)
    with open(path_b, "rb") as f:
        fb = pickle.load(f)
    rows = []
    for label in fa:
        if label not in fb:
            continue
        qa, qb = fa[label]["quantiles"], fb[label]["quantiles"]
        if qa.shape != qb.shape:
            rows.append({"t0": int(fa[label]["t0"]), "week": label, "max_abs_diff": np.inf})
            continue
        diff = np.abs(qa.to_numpy(dtype=float) - qb.to_numpy(dtype=float)).max()
        rows.append({"t0": int(fa[label]["t0"]), "week": label, "max_abs_diff": float(diff)})
    only_a = [k for k in fa if k not in fb]
    only_b = [k for k in fb if k not in fa]
    return pd.DataFrame(rows), only_a, only_b


def compare_distribution_files(path_a, path_b):
    """
    Compare two `mcmc_distributions.pkl` window by window: maximum absolute difference of the R0 samples.

    The posterior samples are a deterministic function of the chains, so two runs built from the same chains
    give a difference of 0 (the forecasts, instead, are simulated again and differ by the sampling noise).

    Returns
    -------
    DataFrame with the columns t0, max_abs_diff_R0, for the windows in both files, and the lists of the windows (t0)
    only in the first and only in the second file.
    """
    with open(path_a, "rb") as f:
        da = pickle.load(f)
    with open(path_b, "rb") as f:
        db = pickle.load(f)
    wa = {int(t): i for i, t in enumerate(da["weeks"])}
    wb = {int(t): i for i, t in enumerate(db["weeks"])}
    rows = []
    for t0 in sorted(set(wa) & set(wb)):
        ra, rb = np.asarray(da["R0s_samples"][wa[t0]], float), np.asarray(db["R0s_samples"][wb[t0]], float)
        diff = np.inf if ra.shape != rb.shape else float(np.abs(ra - rb).max())
        rows.append({"t0": t0, "max_abs_diff_R0": diff})
    return pd.DataFrame(rows), sorted(set(wa) - set(wb)), sorted(set(wb) - set(wa))

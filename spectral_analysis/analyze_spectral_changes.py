"""Participant-level Rest-to-Movie spectral changes and paired population effects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from extract_spectral_features import BANDS, DEFAULT_FEATURES, HERE, load_windows

FEATURES = [f"abs_{b}" for b in BANDS] + [f"rel_{b}" for b in BANDS]
PRIMARY = [f"delta_{f}" for f in FEATURES]
SECONDARY = [f"delta_clr_{b}" for b in BANDS] + [f"delta_logsd_{f}" for f in FEATURES]
SEED = 20261209
N_PERMUTATIONS = 9999
N_BOOTSTRAPS = 2000
N_LEVEL_BOOTSTRAPS = 200
N_RELEASE_BOOTSTRAPS = 500
DEFAULT_OUTPUT = HERE.parent / "results" / "spectral_changes"


def global_feats(bp, rel):
    """Window-level log10 channel-mean power and channel-mean relative power."""
    if bp.shape != rel.shape or bp.ndim != 3 or bp.shape[1:] != (128, 4):
        raise ValueError("Expected matching windows × 128 × 4 power arrays")
    if not np.isfinite(bp).all() or np.any(bp <= 0) or not np.isfinite(rel).all() or not np.allclose(rel.sum(-1), 1, atol=2e-5):
        raise ValueError("Invalid spectral features")
    return np.concatenate([np.log10(bp.astype(np.float64).mean(1)),
                           rel.astype(np.float64).mean(1)], axis=1)


def clr(power):
    logs = np.log(power)
    return logs - logs.mean(axis=-1, keepdims=True)


def load_features(feature_dir, subjects):
    rows, participants = [], []
    for subject in subjects:
        with np.load(feature_dir / f"{subject}.npz", allow_pickle=False) as z:
            if z["subject_id"].item() != subject:
                raise ValueError("Subject identity differs from filename")
            release = str(z["release"].item())
            row = {"subject_id": subject, "release": release,
                   "movie_alignment_pass": bool(z["movie_alignment_pass"].item())}
            for condition in ("rest", "movie"):
                features = global_feats(z[f"{condition}_bp"], z[f"{condition}_rel"])
                ids, starts, blocks = (z[f"{condition}_{key}"] for key in ("window_ids", "starts", "blocks"))
                n = len(features)
                if n < 5 or not (len(ids) == len(starts) == len(blocks) == n) or len(set(ids)) != n or np.any(np.diff(starts) < 400):
                    raise ValueError(f"Invalid accepted windows for {subject} {condition}")
                for index, value in enumerate(features):
                    rows.append(dict(subject_id=subject, release=release, condition=condition,
                                     window_id=str(ids[index]), start_sample=int(starts[index]),
                                     block=int(blocks[index]), **dict(zip(FEATURES, value))))
                row[f"n_{condition}"] = n
                if condition == "rest":
                    row["n_rest_blocks"] = len(np.unique(blocks))
                    row["valid_open_total_sec"] = float(z["rest_duration_sec"])
                    row["rest_accept_frac"] = 4 * n / row["valid_open_total_sec"]
                mean, sd = features.mean(axis=0), features.std(axis=0, ddof=1)
                for index, feature in enumerate(FEATURES):
                    row[f"{condition}_{feature}"] = mean[index]
                    row[f"{condition}_logsd_{feature}"] = np.log(sd[index]) if sd[index] > 0 else np.nan
            for feature in FEATURES:
                delta = row[f"movie_{feature}"] - row[f"rest_{feature}"]
                row[f"delta_{feature}"] = delta
                row[f"absdelta_{feature}"] = abs(delta)
                row[f"delta_logsd_{feature}"] = row[f"movie_logsd_{feature}"] - row[f"rest_logsd_{feature}"]
            composition = [clr(np.array([row[f"{condition}_rel_{b}"] for b in BANDS]))
                           for condition in ("rest", "movie")]
            for band, delta in zip(BANDS, composition[1] - composition[0]):
                row[f"delta_clr_{band}"] = delta
            participants.append(row)
    win = pd.DataFrame(rows)
    if not win.window_id.is_unique:
        raise ValueError("Duplicate window identities among participant archives")
    return pd.DataFrame(participants), win


def covariates(P):
    """Centred design for nuisance-adjusted intercept and HC3 uncertainty."""
    age = P.age.to_numpy(float)
    centered_age = age - age.mean()
    C = pd.DataFrame({"age": centered_age, "age2": centered_age ** 2 - np.mean(centered_age ** 2),
                      "male": (P.sex.to_numpy() == "M").astype(float)})
    rel = pd.get_dummies(pd.Categorical(P.release, categories=release_order(P.release)),
                         prefix="rel", drop_first=True).astype(float)
    C = pd.concat([C, rel.reset_index(drop=True)], axis=1)
    C["log_n_rest"] = np.log(P.n_rest.to_numpy())
    C["log_n_movie"] = np.log(P.n_movie.to_numpy())
    C["bad_rest"] = P.n_rest_final_combined_bad_channels.to_numpy(float)
    C["bad_movie"] = P.n_movie_final_combined_bad_channels.to_numpy(float)
    C["rest_accept_frac"] = P.rest_accept_frac.to_numpy(float)
    if not np.isfinite(C.to_numpy()).all():
        raise ValueError("Nonfinite covariates")
    C = C.loc[:, C.std() > 0]
    return C - C.mean()


def adjusted_mean(y, C):
    X = np.column_stack([np.ones(len(y)), C.values])
    inverse = np.linalg.pinv(X.T @ X)
    b = inverse @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, inverse, X)
    if np.any(h >= 1 - 1e-10):
        return float(b[0]), np.nan
    V = inverse @ (X.T * (e / (1 - h)) ** 2) @ X @ inverse
    return float(b[0]), float(np.sqrt(max(V[0, 0], 0)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty(len(p))
    running = 0.0
    for j, i in enumerate(order):
        running = max(running, min(1, (len(p) - j) * p[i]))
        out[i] = running
    return out


def bootstrap_mean(d, rng, draws):
    return np.quantile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)], [.025, .975])


def dz(d):
    sd = d.std(ddof=1) if len(d) > 1 else 0
    return d.mean() / sd if sd > 0 else np.nan


def paired_effects(P, rng, cov=None, nperm=N_PERMUTATIONS, nb=N_BOOTSTRAPS):
    """Participant bootstrap and shared-family two-sided sign-flip tests."""
    rows = []
    for family, columns in (("primary", PRIMARY), ("secondary", SECONDARY),
                            ("levels", [f"{c}_{f}" for c in ("rest", "movie") for f in FEATURES])):
        signs = rng.choice([-1.0, 1.0], size=(nperm, len(P)))
        for column in columns:
            y = P[column].to_numpy(float)
            valid = np.isfinite(y)
            d = y[valid]
            if len(d) < 2:
                rows.append(dict(family=family, measure=column, n=len(d), p_signflip=np.nan))
                continue
            lo, hi = bootstrap_mean(d, rng, N_LEVEL_BOOTSTRAPS if family == "levels" else nb)
            row = dict(family=family, measure=column, n=len(d), mean=d.mean(),
                       median=np.median(d), sd=d.std(ddof=1),
                       mad=stats.median_abs_deviation(d, scale="normal"), ci_lo=lo, ci_hi=hi)
            if family != "levels":
                null = np.abs(signs[:, valid] @ d) / len(d)
                row.update(dz=dz(d), frac_positive=np.mean(d > 0), frac_negative=np.mean(d < 0),
                           p_signflip=(1 + np.sum(null >= abs(d.mean()))) / (nperm + 1),
                           p_wilcoxon=stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
                if cov is not None:
                    design = cov.loc[valid].reset_index(drop=True)
                    design = design - design.mean()
                    adj, se = adjusted_mean(d, design)
                    row.update(adj_mean=adj, adj_se_hc3=se, adj_ci_lo=adj-1.96*se, adj_ci_hi=adj+1.96*se)
            if column in [f"delta_abs_{band}" for band in BANDS]:
                row["geo_ratio_movie_over_rest"] = 10 ** row["mean"]
            rows.append(row)
    effects = pd.DataFrame(rows)
    for family in ("primary", "secondary"):
        mask = effects.family.eq(family)
        # Undefined secondary effects still occupy their prespecified family slots.
        values = effects.loc[mask, "p_signflip"]
        corrected = holm(values.fillna(1).to_numpy())
        effects.loc[mask, "p_holm"] = np.where(values.notna(), corrected, np.nan)
    return effects


def release_order(values):
    return sorted(set(values), key=lambda s: (0, int(s[1:])) if str(s).startswith("R") and str(s)[1:].isdigit() else (1, str(s)))


def release_effects(P, rng):
    rows = []
    for column in PRIMARY + SECONDARY:
        pooled = P[column].mean()
        means, ses = [], []
        for release in release_order(P.release):
            d = P.loc[P.release == release, column].dropna().to_numpy(float)
            if not len(d):
                continue
            lo, hi = bootstrap_mean(d, rng, N_RELEASE_BOOTSTRAPS)
            sd = d.std(ddof=1) if len(d) > 1 else np.nan
            means.append(d.mean())
            ses.append(sd / np.sqrt(len(d)))
            rows.append(dict(measure=column, release=release, n=len(d), mean=d.mean(), median=np.median(d),
                             sd=sd, dz=dz(d), ci_lo=lo, ci_hi=hi,
                             same_sign_as_pooled=np.sign(d.mean()) == np.sign(pooled), frac_positive=np.mean(d > 0)))
        means, ses = np.asarray(means), np.asarray(ses)
        valid = np.isfinite(ses) & (ses > 0)
        if valid.sum() >= 2:
            weights = 1 / ses[valid] ** 2
            fixed = np.sum(weights * means[valid]) / weights.sum()
            Q = np.sum(weights * (means[valid] - fixed) ** 2)
            i2 = max(0, (Q - (valid.sum() - 1)) / Q) if Q > 0 else 0.0
            rows.append(dict(measure=column, release="HETEROGENEITY", n=int(P[column].notna().sum()),
                             mean=fixed, sd=means[valid].std(ddof=1), same_sign_as_pooled=int(np.sum(np.sign(means) == np.sign(pooled))),
                             frac_positive=i2, i2=i2))
    return pd.DataFrame(rows)


def join_metadata(P, metadata_path, recordings_path):
    """Join only age, recorded sex, release and condition-specific ICA bad-channel burden."""
    sep = "\t" if metadata_path.suffix == ".tsv" else ","
    columns = pd.read_csv(metadata_path, sep=sep, nrows=0).columns
    identifier = "participant_id" if "participant_id" in columns else "subject_id"
    release_column = "release_number" if "release_number" in columns else "release"
    cols = [identifier, "age", "sex", release_column]
    bad_fields = ["n_rest_final_combined_bad_channels", "n_movie_final_combined_bad_channels"]
    if recordings_path is None:
        cols += bad_fields
    meta = pd.read_csv(metadata_path, sep=sep, usecols=cols).rename(columns={identifier: "subject_id", release_column: "metadata_release"})
    if not meta.subject_id.is_unique:
        raise ValueError("Duplicate participant metadata")
    out = P.merge(meta, on="subject_id", how="left", validate="one_to_one")
    if not (out.release == out.metadata_release).all() or not np.isfinite(out.age).all() or not out.sex.isin(["F", "M"]).all():
        raise ValueError("Missing or inconsistent age, sex or release metadata")
    if recordings_path is not None:
        rec = pd.read_csv(recordings_path, usecols=["subject_id", "condition", "final_bad_channels"], keep_default_na=False)
        rec["bad_count"] = rec.final_bad_channels.map(lambda x: len([v for v in x.split(";") if v]))
        pivot = rec.pivot(index="subject_id", columns="condition", values="bad_count")
        for condition, field in zip(("rest", "movie"), bad_fields):
            out[field] = out.subject_id.map(pivot[condition])
    if not np.isfinite(out[bad_fields].to_numpy(float)).all():
        raise ValueError("Missing bad-channel counts")
    return out.drop(columns="metadata_release")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--paired-csv", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, help="Accepted-window manifest; defaults beside paired CSV")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--metadata", type=Path, help="Optional age/sex/release and QC metadata for adjusted effects")
    ap.add_argument("--recordings", type=Path, help="Standalone recordings.csv supplying final ICA bad-channel counts")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--participant", nargs="+")
    selection.add_argument("--participants-file", type=Path)
    args = ap.parse_args()
    subjects, expected = load_windows(args.manifest or args.paired_csv.with_name("model_input_manifest.csv"),
                                      args.paired_csv, args.participant, args.participants_file)
    P, W = load_features(args.features_dir, subjects)
    cols = ["subject_id", "release", "condition", "window_id", "start_sample"]
    reference = expected.rename(columns={"start_sample_inclusive": "start_sample"})[cols]
    actual = W[cols]
    if not actual.sort_values("window_id").reset_index(drop=True).equals(reference.sort_values("window_id").reset_index(drop=True)):
        raise ValueError("Spectral archive windows differ from accepted input manifest")
    if args.recordings and not args.metadata:
        ap.error("--recordings requires --metadata for covariate adjustment")
    if args.metadata:
        P = join_metadata(P, args.metadata, args.recordings)
    primary = P[P.movie_alignment_pass].reset_index(drop=True)
    if len(primary) < 2:
        raise ValueError("Paired population statistics require at least two timing-eligible participants")
    if not np.isfinite(primary[PRIMARY].to_numpy()).all():
        raise ValueError("Invalid primary spectral changes")
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    P.to_csv(out / "paired_spectral_features.csv", index=False)
    W.to_csv(out / "window_level_rest_movie.csv.gz", index=False, float_format="%.8g")
    rng = np.random.default_rng(SEED)
    paired_effects(primary, rng, covariates(primary) if args.metadata else None).to_csv(out / "paired_effects.csv", index=False)
    release_effects(primary, rng).to_csv(out / "release_effects.csv", index=False)
    # Timing-atypical participants contribute to condition spectra and a separate
    # condition-level sensitivity summary for the complete paired roster.
    sensitivity = []
    for column in PRIMARY:
        d, all_d = primary[column].to_numpy(), P[column].to_numpy()
        sensitivity.append(dict(measure=column, n_primary=len(d), n_all=len(all_d),
                                mean_primary=d.mean(), dz_primary=dz(d),
                                mean_all=all_d.mean(), dz_all=dz(all_d)))
    pd.DataFrame(sensitivity).to_csv(out / "cohort_sensitivity.csv", index=False)
    print(f"Primary paired cohort: {len(primary)}; all paired: {len(P)}; results: {out}")


if __name__ == "__main__":
    main()

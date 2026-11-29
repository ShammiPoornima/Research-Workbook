"""
Week 2: non-private CTGAN / TVAE baseline + fidelity + TSTR evaluation.

Reads the splits made by week1_data_split.py (target_train.csv, test.csv), trains ONE generator
on target_train only, samples synthetic data, and scores it three ways:
  - fidelity : per-column KS, real-vs-synthetic classifier AUC (0.5 = indistinguishable),
               SDV quality score, distance-to-closest-record (DCR), synthetic fraud share
  - utility  : TSTR (train classifiers on synthetic, test on the REAL test set) -> AUPRC etc.
  - sampling : "natural" (whatever class mix the generator learned) and "matched"
               (forced to the real class counts, so the classifier always sees some fraud)

Real-data upper bound (no generator needed; run this FIRST):
  python week2_nondp_baseline.py --splits splits --real-baseline --out runs
  (add --val-source target_train to hold the validation data out of target_train instead)
Threshold rule: thresholds are chosen on a real VALIDATION set, never on test labels.

Quick debug run (CPU, minutes):
  python week2_nondp_baseline.py --splits splits --model ctgan --epochs 2 --n-train 5000 --out runs_debug
Timing run (GPU):   ... --epochs 5      (multiply the time by epochs_final / 5)
Real run (GPU):     ... --epochs 300 --seed 0   (repeat for each model and seed)
"""
import argparse, json, os, random, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
FEATS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]


# ----------------------------------------------------------------------------- helpers
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def scores(y, p):
    """Threshold-FREE metrics only (these never need validation data)."""
    return {"auprc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}


def pick_threshold(y_val, p_val, min_prec=0.80):
    """Choose the decision threshold on VALIDATION data only: the threshold with the highest recall
    among those reaching precision >= min_prec. Test labels must never be used for this."""
    if y_val.sum() == 0:
        return None
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    ok = np.where(prec[:-1] >= min_prec)[0]
    if len(ok) == 0:
        return None
    return float(thr[ok[np.argmax(rec[:-1][ok])]])


def threshold_metrics(y_test, p_test, thr):
    """Apply the already-chosen threshold to the test set ONCE."""
    if thr is None:
        return {"note": "no validation threshold reaches the target precision"}
    pred = p_test >= thr
    tp = int((pred & (y_test == 1)).sum()); fp = int((pred & (y_test == 0)).sum())
    fn = int((~pred & (y_test == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"threshold": thr, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(1e-12, prec + rec),
            "fpr": fp / max(1, int((y_test == 0).sum())), "tp": tp, "fp": fp, "fn": fn}


def bootstrap_ci(y, p, n_boot=200, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() > 0:
            rows.append(scores(y[i], p[i]))
    b = pd.DataFrame(rows)
    return {c: [float(b[c].quantile(0.025)), float(b[c].quantile(0.975))] for c in b.columns}


def to_model_space(df, log_amount):
    out = df[FEATS + ["Class"]].copy()
    if log_amount:
        out["Amount"] = np.log1p(out["Amount"])
    return out


def from_model_space(df, log_amount):
    out = df.copy()
    if log_amount:
        out["Amount"] = np.clip(np.expm1(out["Amount"]), 0, None)
    out["Class"] = out["Class"].astype(int)
    return out


def subsample_debug(df, n, seed):
    """Keep ALL fraud rows so debug runs still contain the minority class; NOT comparable to real runs."""
    fraud = df[df.Class == 1]
    normal = df[df.Class == 0].sample(max(0, n - len(fraud)), random_state=seed)
    return pd.concat([fraud, normal]).sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------- generator
def _unwrap(x, table="fraud"):
    """SDV 2.x can return {table_name: DataFrame}; SDV 1.x returns a DataFrame."""
    if isinstance(x, dict):
        return x[table] if table in x else next(iter(x.values()))
    return x


def fit_any(synth, df, table="fraud"):
    """SDV 2.x wants fit({table_name: DataFrame}); SDV 1.x wants fit(DataFrame)."""
    try:
        synth.fit(df)
    except Exception as e:
        if type(e).__name__ == "InvalidDataTypeError" or "dictionary" in str(e):
            synth.fit({table: df})
        else:
            raise


def build_metadata(df, table="fraud"):
    """Build SDV metadata in a way that works across SDV versions (1.x and 2.x).
    Returns (metadata, upd) where upd(column, sdtype=...) changes a column type."""
    from sdv.metadata import Metadata
    meta, errors = None, []
    tries = [
        ("detect_from_dataframes(infer_keys=None)", lambda: Metadata.detect_from_dataframes({table: df}, infer_keys=None)),
        ("detect_from_dataframes", lambda: Metadata.detect_from_dataframes({table: df})),
        ("detect_from_dataframe", lambda: Metadata.detect_from_dataframe(df, table_name=table)),
    ]
    for name, fn in tries:
        try:
            meta = fn(); break
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:100]}")
    if meta is None:
        try:                                              # very old SDV
            from sdv.metadata import SingleTableMetadata
            meta = SingleTableMetadata(); meta.detect_from_dataframe(df)
            return meta, (lambda col, **kw: meta.update_column(column_name=col, **kw))
        except Exception as e:
            errors.append(f"SingleTableMetadata: {type(e).__name__}: {str(e)[:100]}")
            raise RuntimeError("Could not build SDV metadata. Tried:\n  " + "\n  ".join(errors) +
                               "\nMetadata methods in this SDV version: " +
                               ", ".join(m for m in dir(Metadata) if not m.startswith("_")))
    try:                                                  # we have no key column; drop any key SDV guessed
        meta.remove_primary_key(table_name=table)
    except Exception:
        pass

    def upd(col, **kw):
        try:
            meta.update_column(column_name=col, table_name=table, **kw)
        except TypeError:
            meta.update_column(column_name=col, **kw)
    return meta, upd


def train_generator(kind, train_model_space, epochs, batch_size, cuda, seed):
    meta, upd = build_metadata(train_model_space)
    for c in FEATS:
        upd(c, sdtype="numerical")
    upd("Class", sdtype="categorical")

    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
    cls = CTGANSynthesizer if kind == "ctgan" else TVAESynthesizer
    set_seed(seed)
    try:
        synth = cls(meta, epochs=epochs, batch_size=batch_size, cuda=cuda, verbose=False)
    except TypeError:                                     # a newer SDV may rename or drop `cuda`
        synth = cls(meta, epochs=epochs, batch_size=batch_size, verbose=False)
    t0 = time.time()
    fit_any(synth, train_model_space)
    return synth, meta, time.time() - t0


def sample_natural(synth, n):
    return _unwrap(synth.sample(num_rows=n))


def _fraud_count(df):
    return int((df["Class"].astype(int) == 1).sum())


def sample_matched(synth, n_fraud, n_normal, kind="ctgan", pool_rows=300_000):
    """Force the real class counts (n_fraud fraud rows + n_normal normal rows).
    Returns (df_or_None, ok, info). If the generator cannot produce enough fraud rows, ok=False and
    `info` says how many it managed - that is itself a finding worth reporting, not a crash.
      CTGAN: SDV conditional sampling first (efficient for CTGAN), then the pool method below.
      TVAE : conditional sampling is slow rejection sampling, so go straight to the pool method.
      pool : draw a big natural sample, then pick rows class by class."""
    if kind == "ctgan":
        try:
            from sdv.sampling import Condition
            conds = [Condition(num_rows=n_fraud, column_values={"Class": 1}),
                     Condition(num_rows=n_normal, column_values={"Class": 0})]
            df = _unwrap(synth.sample_from_conditions(conditions=conds, max_tries_per_batch=100))
            if _fraud_count(df) >= n_fraud:
                return df.sample(frac=1, random_state=0).reset_index(drop=True), True, "SDV conditional sampling"
            print(f"  [conditional sampling returned only {_fraud_count(df)} of {n_fraud} fraud rows; using pool method]")
        except Exception as e:
            print(f"  [conditional sampling failed: {type(e).__name__}: {str(e)[:100]}; using pool method]")
    pool = _unwrap(synth.sample(num_rows=pool_rows)).copy()
    pool["Class"] = pool["Class"].astype(int)
    fr, no = pool[pool.Class == 1], pool[pool.Class == 0]
    rate = len(fr) / len(pool)
    if len(fr) < n_fraud or len(no) < n_normal:
        return None, False, (f"generator produced only {len(fr)} fraud rows in a pool of {len(pool)} "
                             f"({rate:.4%}); {n_fraud} needed")
    out = pd.concat([fr.sample(n_fraud, random_state=0), no.sample(n_normal, random_state=0)])
    return out.sample(frac=1, random_state=0).reset_index(drop=True), True, \
        f"pool of {pool_rows} rows (generator fraud rate {rate:.4%})"


# ----------------------------------------------------------------------------- fidelity
def fidelity(real_orig, syn_orig, real_ms, syn_ms, meta, seed):
    rng = np.random.default_rng(seed)
    out = {"synthetic_fraud_share": float(syn_orig["Class"].mean()),
           "real_fraud_share": float(real_orig["Class"].mean())}
    # 1) per-column KS (lower = better) on the model-space columns
    ks = [ks_2samp(real_ms[c], syn_ms[c]).statistic for c in FEATS]
    out["ks_mean"], out["ks_max"] = float(np.mean(ks)), float(np.max(ks))
    # 1b) correlation distance: mean |corr_real - corr_synthetic| over all column pairs (own implementation,
    #     same idea as SDMetrics "pair trends"; note PCA columns are ~uncorrelated, so this is a weak signal here)
    out["corr_dist"] = float(np.nanmean(np.abs(real_ms[FEATS].corr().values - syn_ms[FEATS].corr().values)))
    # 2) real-vs-synthetic classifier AUC (0.5 = cannot tell apart)
    m = min(20000, len(real_ms), len(syn_ms))
    r = real_ms[FEATS].sample(m, random_state=seed); s = syn_ms[FEATS].sample(m, random_state=seed)
    X = pd.concat([r, s]); y = np.r_[np.zeros(m), np.ones(m)]
    out["c2st_auc"] = float(cross_val_score(HistGradientBoostingClassifier(max_iter=100), X, y,
                                            cv=3, scoring="roc_auc").mean())
    # 3) SDV quality score (column shapes + pair trends; weak for PCA features, see notes)
    try:
        from sdv.evaluation.single_table import evaluate_quality
        try:
            q = evaluate_quality(real_ms, syn_ms, meta, verbose=False)
        except Exception:                                  # SDV 2.x may want {table: DataFrame}
            q = evaluate_quality({"fraud": real_ms}, {"fraud": syn_ms}, meta, verbose=False)
        out["sdv_quality"] = float(q.get_score())
        for _, row in q.get_properties().iterrows():
            out["sdv_" + row["Property"].replace(" ", "_").lower()] = float(row["Score"])
    except Exception as e:
        out["sdv_quality_error"] = f"{type(e).__name__}: {str(e)[:80]}"   # optional score; safe to ignore
    # 4) distance to closest record: synthetic->train vs held-out real->train
    sc = StandardScaler().fit(real_ms[FEATS])
    nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(real_ms[FEATS].sample(min(50000, len(real_ms)), random_state=seed)))
    d_syn = nn.kneighbors(sc.transform(syn_ms[FEATS].sample(min(5000, len(syn_ms)), random_state=seed)))[0].ravel()
    out["dcr_synthetic_median"] = float(np.median(d_syn))
    return out


def attach_test_dcr(fid, train_ms, test_ms, seed):
    sc = StandardScaler().fit(train_ms[FEATS])
    nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(train_ms[FEATS].sample(min(50000, len(train_ms)), random_state=seed)))
    d = nn.kneighbors(sc.transform(test_ms[FEATS].sample(min(5000, len(test_ms)), random_state=seed)))[0].ravel()
    fid["dcr_real_test_median"] = float(np.median(d))      # synthetic much SMALLER than this => memorisation
    return fid


# ----------------------------------------------------------------------------- TSTR
def tstr(syn_orig, test_orig, val_orig, seed, tag):
    """Train on syn_orig, score on the REAL test set. The threshold-dependent numbers use a threshold
    chosen on the REAL validation set (val_orig), which is disjoint from the generator's training
    data and from the test set."""
    res = {}
    if syn_orig["Class"].nunique() < 2 or syn_orig["Class"].sum() < 5:
        print(f"  [{tag}] training data has <5 fraud rows -> classifier utility not possible")
        return {"note": "fewer than 5 fraud rows"}
    prep = lambda d: d[FEATS].assign(Amount=np.log1p(d["Amount"]))
    Xs, ys = prep(syn_orig), syn_orig["Class"].values
    Xv, yv = prep(val_orig), val_orig["Class"].values
    Xt, yt = prep(test_orig), test_orig["Class"].values
    models = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                                               class_weight="balanced_subsample", random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        w = (ys == 0).sum() / max(1, (ys == 1).sum())
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, scale_pos_weight=w,
                                          eval_metric="aucpr", n_jobs=-1, random_state=seed)
    except ImportError:
        pass
    for name, m in models.items():
        m.fit(Xs, ys)
        pv, pt = m.predict_proba(Xv)[:, 1], m.predict_proba(Xt)[:, 1]
        thr = pick_threshold(yv, pv)
        res[name] = {"point": scores(yt, pt), "ci95": bootstrap_ci(yt, pt),
                     "at_validation_threshold": threshold_metrics(yt, pt, thr)}
        s_, t_ = res[name]["point"], res[name]["at_validation_threshold"]
        extra = (f" | @val-threshold: precision {t_['precision']:.3f}, recall {t_['recall']:.3f}"
                 if "recall" in t_ else " | no validation threshold reaches precision 0.8")
        print(f"  [{tag}] {name:12s} AUPRC {s_['auprc']:.3f} | ROC-AUC {s_['roc_auc']:.3f}{extra}")
    return res


def load_validation(splits_dir, out_dir, seed=42):
    """Validation = a fixed stratified third of reference.csv (real data the generator never sees).
    The other two thirds are saved as reference_attack.csv for the later MIA (disjoint from validation)."""
    os.makedirs(out_dir, exist_ok=True)
    vpath, rpath = os.path.join(out_dir, "validation.csv"), os.path.join(out_dir, "reference_attack.csv")
    if os.path.exists(vpath):
        return pd.read_csv(vpath)
    ref = pd.read_csv(os.path.join(splits_dir, "reference.csv"))
    ref_attack, val = train_test_split(ref, test_size=1 / 3, stratify=ref["Class"], random_state=seed)
    val.to_csv(vpath, index=False); ref_attack.to_csv(rpath, index=False)
    print(f"created validation.csv ({len(val)} rows, {int(val.Class.sum())} fraud) and "
          f"reference_attack.csv ({len(ref_attack)} rows, {int(ref_attack.Class.sum())} fraud) in {out_dir}/")
    return val


def run_real_baseline(a):
    """Upper bound: classifiers trained on REAL training data. Threshold chosen on validation, test used once."""
    train = pd.read_csv(os.path.join(a.splits, "target_train.csv"))
    test = pd.read_csv(os.path.join(a.splits, "test.csv"))
    if a.val_source == "target_train":      # hold out 20% of target_train, fit on the other 80%
        fit_df, val = train_test_split(train, test_size=0.2, stratify=train["Class"], random_state=42)
        print(f"validation = 20% of target_train ({int(val.Class.sum())} fraud rows); fitting on the other 80%")
    else:                                    # fit on all of target_train, validate on a slice of reference
        fit_df, val = train, load_validation(a.splits, a.out)
        print(f"validation = slice of reference ({int(val.Class.sum())} fraud rows); fitting on all of target_train")
    res = tstr(fit_df, test, val, a.seed, "real")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"real_baseline_{a.val_source}_seed{a.seed}.json")
    with open(path, "w") as f:
        json.dump({"val_source": a.val_source, "test_fraud_rows": int(test.Class.sum()), "results": res}, f, indent=2)
    print(f"saved {path}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--model", choices=["ctgan", "tvae"], default="ctgan")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=0, help="debug only: subsample target_train (keeps all fraud)")
    ap.add_argument("--no-log-amount", action="store_true")
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--real-baseline", action="store_true",
                    help="no generator: train classifiers on REAL target_train, score on test (upper bound)")
    ap.add_argument("--val-source", choices=["reference", "target_train"], default="reference",
                    help="real-baseline only: where the threshold-validation data comes from")
    a = ap.parse_args()
    log_amount = not a.no_log_amount
    if a.real_baseline:
        run_real_baseline(a); return
    try:
        import sdv
    except ImportError:
        raise SystemExit("SDV is not installed. Run:  pip install sdv xgboost   (Kaggle: turn Internet on first)")
    print(f"sdv version: {sdv.__version__}")

    try:
        import torch; cuda = torch.cuda.is_available() and not a.no_cuda
    except ImportError:
        cuda = False
    print(f"model={a.model} epochs={a.epochs} seed={a.seed} cuda={cuda} log_amount={log_amount}")

    train = pd.read_csv(os.path.join(a.splits, "target_train.csv"))
    test = pd.read_csv(os.path.join(a.splits, "test.csv"))
    if a.n_train:
        train = subsample_debug(train, a.n_train, a.seed)
        print(f"DEBUG subsample: {len(train)} rows, fraud share {train.Class.mean():.3%} (not comparable to real runs)")
    n_fraud, n = int(train.Class.sum()), len(train)
    val = load_validation(a.splits, a.out)

    train_ms, test_ms = to_model_space(train, log_amount), to_model_space(test, log_amount)
    synth, meta, secs = train_generator(a.model, train_ms, a.epochs, a.batch_size, cuda, a.seed)
    print(f"trained in {secs:.0f}s ({secs / a.epochs:.1f}s/epoch)")

    result = {"config": vars(a) | {"cuda": cuda, "n_train_rows": n, "n_train_fraud": n_fraud, "train_seconds": secs}}
    os.makedirs(a.out, exist_ok=True)
    stem = f"{a.model}_nondp_seed{a.seed}"

    for mode in ("natural", "matched"):
        if mode == "natural":
            syn_ms = sample_natural(synth, n); ok, info = True, "natural sample"
        else:
            syn_ms, ok, info = sample_matched(synth, n_fraud, n - n_fraud, kind=a.model)
        if not ok:
            print(f"\n== {mode} sampling FAILED: {info} ==")
            result[mode] = {"note": info}
            continue
        syn = from_model_space(syn_ms, log_amount)
        syn.to_csv(os.path.join(a.out, f"{stem}_{mode}.csv"), index=False)
        print(f"\n== {mode} sampling: {len(syn)} rows, fraud share {syn.Class.mean():.3%} ==")
        fid = fidelity(train, syn, train_ms, syn_ms.assign(Class=syn_ms['Class'].astype(train_ms['Class'].dtype)), meta, a.seed)
        fid = attach_test_dcr(fid, train_ms, test_ms, a.seed)
        print("  fidelity:", {k: round(v, 4) if isinstance(v, float) else v for k, v in fid.items()})
        result[mode] = {"sampling_method": info, "fidelity": fid, "tstr": tstr(syn, test, val, a.seed, mode)}

    with open(os.path.join(a.out, f"{stem}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {stem}.json (+ synthetic CSVs) to {a.out}/")


if __name__ == "__main__":
    main()

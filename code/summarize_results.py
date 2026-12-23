"""Print a compact summary of every results file.
Usage (from the repo root or from the code folder):
    python code/summarize_results.py            # looks in runs*/ and code/runs*/
    python code/summarize_results.py code/runs  # or give a folder explicitly
"""
import glob, json, sys

folders = sys.argv[1:] or ["runs*", "code/runs*"]
gen_files, base_files = [], []
for f in folders:
    gen_files += glob.glob(f"{f}/*_nondp_seed*.json")
    base_files += glob.glob(f"{f}/real_baseline_*.json")
if not gen_files and not base_files:
    print("No result files found. Looked in:", folders, "| current folder is where you ran the command from.")

for f in sorted(set(gen_files)):
    r = json.load(open(f)); c = r["config"]
    print(f"\n{f}: model={c['model']} epochs={c['epochs']} train_seconds={c['train_seconds']:.0f} "
          f"({c['train_seconds']/c['epochs']:.1f}s/epoch) cuda={c['cuda']} train_rows={c['n_train_rows']}")
    for mode in ("natural", "matched"):
        m = r.get(mode, {})
        if "fidelity" not in m:
            print(f"  {mode}: {m.get('note')}"); continue
        fd = m["fidelity"]
        print(f"  {mode}: fraud share {fd['synthetic_fraud_share']:.4%} | KS mean {fd['ks_mean']:.3f} | "
              f"corr_dist {fd['corr_dist']:.3f} | C2ST AUC {fd['c2st_auc']:.3f} | "
              f"DCR synthetic {fd['dcr_synthetic_median']:.2f} vs real {fd['dcr_real_test_median']:.2f}")
        for name, v in (m.get("tstr") or {}).items():
            if isinstance(v, dict) and "point" in v:
                lo, hi = v["ci95"]["auprc"]
                print(f"     {name:12s} AUPRC {v['point']['auprc']:.3f} [{lo:.3f}-{hi:.3f}] ROC-AUC {v['point']['roc_auc']:.3f}")
            else:
                print("     ", name, v)

for f in sorted(set(base_files)):
    r = json.load(open(f)); print(f"\n{f}")
    for name, v in r["results"].items():
        lo, hi = v["ci95"]["auprc"]
        print(f"     {name:12s} AUPRC {v['point']['auprc']:.3f} [{lo:.3f}-{hi:.3f}] ROC-AUC {v['point']['roc_auc']:.3f}")

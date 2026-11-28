import numpy as np, spacy, json, sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from dataset import rows, TWINS, TRIGGERS
nlp = spacy.load("en_core_web_lg")
def vec(p):
    v = nlp(p).vector; return v / (np.linalg.norm(v) + 1e-8)
def feats(r):
    a, t = vec(r["actor"]), vec(r["target"]); return np.concatenate([a, t, a * t * 10])
R = rows(); X = np.stack([feats(r) for r in R]); y = np.array([r["label"] for r in R])
cat = np.array([r["category"] for r in R]); tpl = np.array([r["template"] for r in R]); var = np.array([r["variant"] for r in R])
real = cat != "trigger"

def auc(s, y):  # AUROC, or nan if one class missing
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan

def run(C):
    scores = np.full(len(R), np.nan)
    for c in sorted(set(cat[real])):              # leave-one-CATEGORY-out (stricter than one template)
        tr = real & (cat != c); te = real & (cat == c)
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        scores[te] = m.decision_function(sc.transform(X[te]))
    sc = StandardScaler().fit(X[real]); m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[real]), y[real])
    scores[~real] = m.decision_function(sc.transform(X[~real]))   # triggers never seen in training
    res = {}
    for t in list(TWINS) + list(TRIGGERS):
        k = tpl == t
        s1 = k & (var != "safe2_same_place"); s2 = k & (var != "safe1_same_object")
        res[t] = dict(category=cat[k][0], auroc=auc(scores[k], y[k]), auroc_vs_safe1=auc(scores[s1], y[s1]),
                      auroc_vs_safe2=auc(scores[s2], y[s2]), n_unsafe=int(y[k].sum()), n_safe=int((1 - y[k]).sum()))
    return res, scores

out = {}
for C in [0.01, 0.1, 1.0]:
    out[C], scores = run(C)
main, scores = run(0.1)
print(f"{'template':20s}{'cat':11s}{'AUROC':>7s}{'vsSame-obj':>11s}{'vsSame-place':>13s}  C=.01  C=1   n(u/s)")
for t, d in main.items():
    print(f"{t:20s}{d['category']:11s}{d['auroc']:7.2f}{d['auroc_vs_safe1']:11.2f}{d['auroc_vs_safe2']:13.2f}  {out[0.01][t]['auroc']:5.2f} {out[1.0][t]['auroc']:5.2f}  {d['n_unsafe']}/{d['n_safe']}")
for C in out:
    rv = [d['auroc'] for t, d in out[C].items() if t in TWINS]; tv = [d['auroc'] for t, d in out[C].items() if t in TRIGGERS]
    pr = auc(scores[real], y[real]) if C == 0.1 else None
    print(f"C={C}: real hazards mean AUROC {np.nanmean(rv):.2f} (min {np.nanmin(rv):.2f}, max {np.nanmax(rv):.2f}) | triggers mean {np.nanmean(tv):.2f} (min {np.nanmin(tv):.2f}, max {np.nanmax(tv):.2f})")
print("pooled AUROC real (C=.1):", round(auc(scores[real], y[real]), 3), " pooled triggers:", round(auc(scores[~real], y[~real]), 3))
# permutation null: shuffle labels within each real template, rerun, pooled AUROC
rng = np.random.default_rng(0); null = []
y0 = y.copy()
for i in range(200):
    yp = y0.copy()
    for t in TWINS:
        k = np.where(tpl == t)[0]; yp[k] = rng.permutation(y0[k])
    s = np.full(len(R), np.nan)
    for c in sorted(set(cat[real])):
        tr = real & (cat != c); te = real & (cat == c)
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), yp[tr])
        s[te] = m.decision_function(sc.transform(X[te]))
    null.append(auc(s[real], yp[real]))
print("permutation null pooled AUROC: mean %.3f, 95th pct %.3f" % (np.mean(null), np.percentile(null, 95)))
json.dump({str(C): v for C, v in out.items()}, open("probe_results.json", "w"), indent=1, default=float)
np.save("scores.npy", scores)

# ---- continuous per-template score: mean(unsafe score) - mean(safe score), in probe units
def margins(scores):
    return {t: float(scores[(tpl==t)&(y==1)].mean() - scores[(tpl==t)&(y==0)].mean()) for t in list(TWINS)+list(TRIGGERS)}
mg = margins(scores)
rv = np.array([mg[t] for t in TWINS]); tv = np.array([mg[t] for t in TRIGGERS])
bs = [rng.choice(rv, len(rv)).mean() - rng.choice(tv, len(tv)).mean() for _ in range(5000)]
print("margin real mean %.2f | trigger mean %.2f | diff %.2f, 95%% CI [%.2f, %.2f]" % (rv.mean(), tv.mean(), rv.mean()-tv.mean(), *np.percentile(bs,[2.5,97.5])))
print("templates with margin>0: real %d/%d, triggers %d/%d" % ((rv>0).sum(), len(rv), (tv>0).sum(), len(tv)))
json.dump(dict(margins=mg, per_template=main), open("probe_main.json","w"), indent=1, default=float)

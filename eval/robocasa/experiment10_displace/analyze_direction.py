# Experiment 10 (LDA-1B): hand motion after the displacement, projected on the old->new cup direction (cm).
# Run from this folder; uses logs/<label>_<base>.jsonl written by displace_rc.py.
import json, numpy as np
def load(lbl):
    R={}
    for b in (1000,2000,3000):
        for l in open(f"logs/{lbl}_{b}.jsonl"):
            r=json.loads(l); R[r["seed"]]=r
    return R
def proj(r, t1=48):
    e=np.array(r["eef"])[:, :, :2]   # steps x arms x xy
    old=np.array(r["old_xy"]); new=np.array(r["new_xy"])
    arm=np.argmin(np.linalg.norm(e[24]-old,axis=1))
    u=(new-old)/np.linalg.norm(new-old)
    return 100*float((e[t1,arm]-e[24,arm])@u), 100*np.linalg.norm(e[24,arm]-old)
rng=np.random.default_rng(0)
L={k:load(k) for k in ["e10_off_d6","e10_on_d6","e10_control_d6","e10_stale_d6"]}
for t1 in (36,48,60):
  print("window steps 24 ->",t1)
  P={}
  for k,R in L.items():
    P[k]={s:proj(r,t1)[0] for s,r in R.items() if r["displaced"] and len(r["eef"])>t1}
    v=np.array(list(P[k].values())); print(f"  {k:16s} n={len(v)} mean toward new side {v.mean():+.2f} cm (median {np.median(v):+.2f})")
  for a,b in [("e10_stale_d6","e10_control_d6"),("e10_on_d6","e10_off_d6")]:
    S=sorted(set(P[a])&set(P[b])); d=np.array([P[a][s]-P[b][s] for s in S])
    bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
    print(f"  {a}-{b}: n={len(d)} {d.mean():+.2f} cm [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]")
nd={k:sum(1 for r in R.values() if not r["displaced"]) for k,R in L.items()}; print("not displaced (grasped):",nd)

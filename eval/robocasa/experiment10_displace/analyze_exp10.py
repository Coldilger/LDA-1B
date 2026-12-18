# Experiment 10 (LDA-1B): success, paired differences and the forecast x displacement interaction.
# Run from ../closed_loop/episodes. Exact McNemar via math.comb (no scipy in this env).
import numpy as np, sys
from math import sqrt
from math import comb
def binomtest(k,n,p):
    class R: pass
    r=R(); m=min(k,n-k); r.pvalue=min(1.0,2*sum(comb(n,i) for i in range(m+1))/2**n); return r
def load(p):
    d={}
    for b in (1000,2000,3000):
        for l in open(f"{p}_{b}.txt"):
            i,s,o=l.split(); d[int(s)]=int(o)
    return d
names=dict(off_d0="baseline",on_d0="wm_on",ctl_d0="exp67_control",off_d6="e10_off_d6",on_d6="e10_on_d6",ctl_d6="e10_control_d6",st_d6="e10_stale_d6",st_d0="e10_stale_d0")
D={k:load(v) for k,v in names.items()}
S=sorted(set.intersection(*[set(d) for d in D.values()]))
print("scenes",len(S))
X={k:np.array([D[k][s] for s in S]) for k in D}
def wil(k,n,z=1.96):
    p=k/n; c=(p+z*z/(2*n))/(1+z*z/n); h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return 100*(c-h),100*(c+h)
for k in names: print(f"{k:7s} {X[k].sum():3d}/{len(S)} {100*X[k].mean():5.1f}% [{wil(X[k].sum(),len(S))[0]:.1f},{wil(X[k].sum(),len(S))[1]:.1f}]")
rng=np.random.default_rng(0); n=len(S); B=20000
idx=rng.integers(0,n,(B,n))
def boot(v):
    m=v[idx].mean(1)*100; return v.mean()*100, np.percentile(m,2.5), np.percentile(m,97.5), 2*min((m<=0).mean(),(m>=0).mean())
def mcn(a,b):
    n10=int(((a==1)&(b==0)).sum()); n01=int(((a==0)&(b==1)).sum())
    p=binomtest(n10,n10+n01,0.5).pvalue if n10+n01 else 1.0; return n10,n01,p
for nm,a,b in [("on-off | d0","on_d0","off_d0"),("on-off | d6","on_d6","off_d6"),("stale-ctl | d6","st_d6","ctl_d6"),("stale-ctl | d0","st_d0","ctl_d0"),("ctl d0 vs on d0","ctl_d0","on_d0"),("ctl d6 vs on d6","ctl_d6","on_d6"),("drop off","off_d0","off_d6"),("drop on","on_d0","on_d6")]:
    d=X[a]-X[b]; m,lo,hi,p=boot(d); n10,n01,pm=mcn(X[a],X[b])
    print(f"{nm:16s} {m:+6.1f} [{lo:+.1f},{hi:+.1f}] boot_p={min(p,1):.3f}  discord {n10}/{n01} mcnemar p={pm:.3f}")
for nm,(a,b,c,dd) in {"INT on-off":("on_d6","off_d6","on_d0","off_d0"),"INT stale-ctl":("st_d6","ctl_d6","st_d0","ctl_d0")}.items():
    v=(X[a]-X[b])-(X[c]-X[dd]); m,lo,hi,p=boot(v); print(f"{nm:16s} {m:+6.1f} [{lo:+.1f},{hi:+.1f}] boot_p={min(p,1):.3f}")

"""Checks for run5: exact reproduction, folds, independent detection law, logged logits."""
import json, os, sys, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import run5
o=lambda n,s:json.load(open(f"{H}/out/{n}_s{s}.json")); R=os.path.join(H, "..", "results", "grid", "raw", "")
r=lambda m,e:json.load(open(f"{R}{m}_s101_stcontrast_e{e:.4g}_a0.5_b256_w10_d0_c0_0_0_pdir_f0_r80.json"))
for n,m,e in (("chk5_ce","fed_detected",1/3),("chk5_la1","fed_la",1.0)):
    d=o(n,101)["final"]["f1"]-r(m,e)["final"]["f1"]; print("reproduction",n,d); assert d==0
F=run5.folds(); allq=sum(F,[]); assert len(allq)==len(set(allq))==30
for f in range(6):
    st=run5.store(fold=f); sp=st._splits
    assert not set(st._seq[sp["train"]])&(set(st._seq[sp["test"]])|set(st._seq[sp["val"]])) and not set(st._seq[sp["val"]])&set(st._seq[sp["test"]])
    assert all(np.bincount(st._y[v],minlength=3).min()>0 for v in sp.values()) and abs(np.median(st._g[sp["train"]]))<1e-4
print("folds disjoint, all classes in every split")
# detection law against complex-Gaussian Monte Carlo written from the definition
from src.sensing.inclusion import detection_probability_eta as pd, DP
rng=np.random.default_rng(0); L=400000; z=(rng.normal(size=L)+1j*rng.normal(size=L))/2**.5; a=(rng.normal(size=L)+1j*rng.normal(size=L))/2**.5; w=0
for sw,pf in ((0,1e-4),(1,1e-2)):
    dp=DP.with_(Pfa=pf,swerling=sw)
    for eta in (1/3,.8,3):
        for g in (-8,0,5):
            G=16*.5*eta*10**(g/10); x=G**.5*(a if sw else 1)+z; w=max(w,abs(np.mean(abs(x)**2>-np.log(pf))-float(pd(eta,g,dp))))
print("detection law max |MC-formula| %.4f"%w); assert w<4*.5/L**.5
def f1(y,p): return np.mean([2*((p==c)&(y==c)).sum()/((p==c).sum()+(y==c).sum()) for c in range(3)])
for n,s,f in (("chk5_ce",101,None),("cv0_ce",201,0),("cv3_ce",201,3)):
    st=run5.store(fold=f); d=f1(st._y[st._splits["test"]],np.load(f"{H}/out/{n}_s{s}.npz")["test"].argmax(1))-o(n,s)["f1"][-1]; print("logits F1 - logged last round",n,d); assert abs(d)<1e-9
for n,s in (("het_ce",101),("het_fle",101),("cv0_ce",201),("cv0_fle",201)):
    d=o(n,s); print(n,"F1 %.3f exposure %d skipped %d"%(d["final"]["f1"],sum(d["n_trained"]),d["skipped_clients"]),"detected at least once sim/pred",{c:[round(v,3) for v in x] for c,x in d["inc"].items()})

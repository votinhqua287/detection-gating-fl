"""
Persistent-miss and buffer-oracle runs. The buffer-oracle runs (bufor_sel_*)
are used by the paper; job() is also the worker of run3.py.

Run:  python persistence/run_pilot.py     (NP = number of processes, default 4)
"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"]="1"
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE))
def job(a):
    name,seed,kw=a; out=os.path.join(HERE,"out",f"{name}_s{seed}.json")
    if os.path.exists(out): return name
    import torch; torch.set_num_threads(1)
    from src.data.carrada_dataset import CarradaSampleStore
    from src.fl.sim import SimConfig, run_federated
    from src.paths import crops
    st=CarradaSampleStore(crops(),stat="contrast")
    r=run_federated(st,SimConfig(**kw),seed)
    json.dump({k:r[k] for k in ("final","n_trained","skipped_clients","buf_occ","f1") }|{"pi":r.get("pi_mean")},open(out+".t","w")); os.replace(out+".t",out)
    return name
if __name__=="__main__":
    J=[("repro",101,dict(method="oracle_ipw",eta0=1/3))]
    for s in range(101,121):
        for e,et,p in ((1/3,"sel",.1532),(1.0,"ref",.49)):
            J.append((f"bufor_{et}",s,dict(method="oracle_ipw",eta0=e,buf_oracle=True)))
            J.append((f"pblind_{et}",s,dict(method="fed_detected",eta0=e,persist=True,mcar_p=p)))
            for m in ("fed_detected","fed_classbal","oracle_ipw","fed_la"):
                J.append((f"p_{m}_{et}",s,dict(method=m,eta0=e,persist=True)))
    from multiprocessing import Pool
    t=time.time()
    with Pool(int(os.environ.get("NP",4))) as po:
        for i,n in enumerate(po.imap_unordered(job,J)): print(i+1,len(J),n,round((time.time()-t)/60,1),flush=True)
    print("ALL DONE")

# independent check of pi = 1-(1-p)^n against a direct Monte Carlo of the buffer
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.fl.sim import EpochStream, BufferW
part=np.arange(300); rng=np.random.default_rng(0); p=rng.uniform(.002,.6,300); hit=np.zeros(300); R=1500
for r in range(R):
    s=EpochStream(part,r,0); b=BufferW(10**6); n=np.zeros(300)
    for t in range(80):
        c=s.take(24); n[c]+=1; m=rng.random(24)<p[c]; b.add(c[m],p[c][m],p[c][m])
    hit[b.ids]+=1; pi=1-(1-p)**n if r==0 else pi+(1-(1-p)**n)
print("max |MC-formula| %.4f, 4*MC se %.4f"%(abs(hit/R-pi/R).max(),4*.5/R**.5),"| p .1 ->",round(1-.9**6.4,2))

import numpy as np
from collections import Counter
def pflip(d):
    # Exact two-sided conditional sign-flip reference, integer seed totals.
    d=np.asarray(d)
    assert (d==np.rint(d)).all()
    counts=Counter({0:1})
    for v in d.astype(int):
        old=counts
        counts=Counter()
        for t,n in old.items():
            counts[t+v]+=n
            counts[t-v]+=n
    return sum(n for s,n in counts.items() if abs(s)>=abs(d.sum()))/2**len(d)
def holm(p):
    order=np.argsort(p)
    h=np.zeros(len(p))
    h[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return h


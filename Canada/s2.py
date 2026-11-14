import csv, re, sys, random, numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
import solve
from solve import HAZ, LEX, norm, lang_of, cluster_key, make_synth
from featurize import featurize, tokens, bucket, DIM
from open_vault import try_vault, load_sealed

rows = list(csv.DictReader(open('corpus.csv', encoding='utf-8')))
texts = [r['text'] for r in rows]; y = np.array([HAZ.index(r['label']) for r in rows])
lang = np.array([lang_of(t) for t in texts])
lexw = {h:set() for h in range(9)}
for h,name in enumerate(HAZ):
    for lg in ('en','fr'):
        for p in LEX[name][lg]:
            lexw[h] |= {w for w in norm(p).split() if len(w)>4}
def hits(t):
    T=set(norm(t).split()); return np.array([len(T&lexw[h]) for h in range(9)])
H=np.array([hits(t) for t in texts])
has=H.max(1)>0
cl=cluster_key(texts)
keep=[];seen=Counter()
for i in range(len(rows)):
    if not has[i]: continue
    k=(cl[i],y[i])
    if seen[k]<2: keep.append(i); seen[k]+=1
keep=np.array(keep); print('kept',len(keep))
Xr=featurize([texts[i] for i in keep]); yr=y[keep]; lr=lang[keep]
cell=Counter(zip(yr.tolist(),lr.tolist()))
tg=float(np.median(list(cell.values())))
wr=np.array([np.clip(tg/cell[(h,l)],0.2,5) for h,l in zip(yr,lr)])
print(sorted(cell.items()))
st,ys,ls=make_synth(300,0); Xs=featurize(st)
STOP=set("the of and was were in at to a an on by with for from that this had has have been is are near after during le la les des du de et est etait etaient dans au aux un une sur par avec pour que qui a ont ete sont pres apres pendant on ou en l d s n qu il ils elle y se ce ses leur leurs its their it as be or not no more than about some over".split())
stopb=set(bucket(w) for w in STOP)
def build(C=1.0, sw=1.0, zero_stop=True, k=2):
    X=np.vstack([Xr,Xs]); Y=np.concatenate([yr,ys]); w=np.concatenate([wr,np.full(len(ys),sw)]); L=np.concatenate([lr,ls])
    U=None
    if k>0:
        D=[]
        for h in range(9):
            a,b=X[(Y==h)&(L==1)],X[(Y==h)&(L==0)]
            D.append(a.mean(0)-b.mean(0))
        _,_,Vt=np.linalg.svd(np.array(D),full_matrices=False); U=Vt[:k].T
        X=X-(X@U)@U.T
    clf=LogisticRegression(C=C,max_iter=3000).fit(X,Y,sample_weight=w)
    W,b=clf.coef_.copy(),clf.intercept_.copy()
    if U is not None: W=W-(W@U)@U.T
    if zero_stop: W[:,list(stopb)]=0
    return W,b
def vault(W,b,name=''):
    S=load_sealed()@W.T+b
    print(name,'pred dist',np.bincount(S.argmax(1),minlength=9).tolist(), end=' ')
    r=try_vault(S,verbose=True); print('->',r)
    return r
if __name__=='__main__':
    for C in (0.3,1,3):
        for sw in (1,3):
            for k in (0,2):
                W,b=build(C,sw,True,k); vault(W,b,f'C={C} sw={sw} k={k}')

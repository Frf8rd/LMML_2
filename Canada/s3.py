import random, re, numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
import s2
from s2 import *
from lex2 import LEX2, STRONG
# generic filler sentences from corpus (no hazard hit)
def sents(t): return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-Ý])',t) if s.strip()]
fill={0:set(),1:set()}
for i,t in enumerate(texts):
    ss=sents(t)
    for s in ss[1:]:
        if hits(s).max()==0 and len(s)>15:
            s2_=re.sub(r'\d[\d\s,.]*','0',s)
            fill[lang[i]].add(s)
fill={k:list(v) for k,v in fill.items()}
print('filler',len(fill[0]),len(fill[1]))
PL=solve.PLACES
EN_T=["A {p} struck the area.","Reports described {p} in the region.","There was {p}.","The community was hit by {p}.","{P} caused serious damage.","Residents said {p} was the worst they had seen.","The town was affected by {p}.","Officials confirmed {p}.","Newspapers reported {p} across the district.","{P} was reported."]
FR_T=["{P} a frappé la région.","Les rapports décrivent {p} dans la région.","Il y a eu {p}.","La collectivité a été touchée par {p}.","{P} a causé de graves dommages.","Les résidents disent que {p} était le pire qu'ils aient vu.","La ville a été touchée par {p}.","Les autorités ont confirmé {p}.","Les journaux ont rapporté {p} dans le district.","{P} a été signalé."]
EN_H=["{pl}, {d}.","On {d}, near {pl},","{pl} {pr}, {d}.","Northern {pl}, {d}."]
FR_H=["{pl}, {d}.","Le {d}, près de {pl},","{pl} ({pr}), {d}.","Nord de {pl}, {d}."]
MON_EN="January February March April May June July August September October November December".split()
MON_FR="janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
def synth(n,seed,wordmix=0.5):
    rng=random.Random(seed); T=[];Y=[];L=[]
    for h,name in enumerate(HAZ):
        for li,lg in enumerate(('en','fr')):
            strong=[s for s in STRONG[name] if (lg=='fr')==bool(re.search(r"[éèàçêôûî]|ion|ade|ier|eur|oire|tes?$|que$|oir|ement|aise|ise",s)) or True]
            words=LEX2[name][lg]
            for _ in range(n):
                yr=rng.randint(1900,2020);mo=(MON_FR if li else MON_EN)[rng.randrange(12)]
                d=f"{mo} {yr}" if rng.random()<.5 else (f"{rng.randint(1,28)} {mo} {yr}" if li else f"{mo} {rng.randint(1,28)}, {yr}")
                head=rng.choice(FR_H if li else EN_H).format(pl=rng.choice(PL),d=d,pr=rng.choice(['Qc','Ont.','C.-B.','Man.','Alb.']) if li else rng.choice(['QC','ON','BC','MB','AB']))
                hl=[]
                k=rng.choice([1,1,2,3])
                for _ in range(k):
                    if rng.random()<wordmix:
                        ws=rng.sample(words,rng.choice([2,3,4])); p=' '.join(ws); 
                        hl.append(' '.join(ws).capitalize()+'.')
                    else:
                        cand=[s for s in STRONG[name]]
                        p=rng.choice(cand)
                        tpl=rng.choice(FR_T if li else EN_T)
                        hl.append(tpl.format(p=p,P=p[0].upper()+p[1:]))
                fl=[rng.choice(fill[li]) for _ in range(rng.choice([0,1,2]))]
                txt=head+' '+' '.join(hl+fl)
                T.append(txt);Y.append(h);L.append(li)
    return T,np.array(Y),np.array(L)
if __name__=='__main__':
    import sys
    for n,wm,sw,C,k in [(400,.5,1,1,0),(400,.5,2,1,0),(400,.3,2,1,2),(800,.5,3,1,2),(800,.5,3,3,0),(800,.2,3,1,0),(400,.7,2,.3,2)]:
        T,Ys,Ls=synth(n,0,wm); Xs2=featurize(T)
        X=np.vstack([Xr,Xs2]);Y=np.concatenate([yr,Ys]);L=np.concatenate([lr,Ls]);w=np.concatenate([wr,np.full(len(Ys),sw)])
        U=None
        if k:
            D=[X[(Y==h)&(L==1)].mean(0)-X[(Y==h)&(L==0)].mean(0) for h in range(9)]
            _,_,Vt=np.linalg.svd(np.array(D),full_matrices=False);U=Vt[:k].T;X=X-(X@U)@U.T
        clf=LogisticRegression(C=C,max_iter=3000).fit(X,Y,sample_weight=w)
        W,b=clf.coef_.copy(),clf.intercept_.copy()
        if U is not None:W=W-(W@U)@U.T
        W[:,list(stopb)]=0
        np.savez(f'm_{n}_{wm}_{sw}_{C}_{k}.npz',W=W,b=b)
        vault(W,b,f'n={n} wm={wm} sw={sw} C={C} k={k}')

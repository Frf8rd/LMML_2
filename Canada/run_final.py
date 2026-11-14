"""Reproduce: python run_final.py   (needs solve.py, lex2.py, s2.py, s3.py, featurize.py, open_vault.py + materials in same folder)"""
import numpy as np
from sklearn.linear_model import LogisticRegression
import s3
from s3 import *
T,Ys,Ls=synth(400,0,0.5); Xs2=featurize(T)
X=np.vstack([Xr,Xs2]);Y=np.concatenate([yr,Ys]);w=np.concatenate([wr,np.full(len(Ys),1.0)])
clf=LogisticRegression(C=1,max_iter=3000).fit(X,Y,sample_weight=w)
W,b=clf.coef_.copy(),clf.intercept_.copy(); W[:,list(stopb)]=0
np.savez('final_model.npz',W=W,b=b)
vault(W,b,'final')

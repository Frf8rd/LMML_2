import lagoon as L
from lagoon import *
def outcomes(r,c,h,a):
    # list of (prob,(r,c,h,landed))
    res=[]
    pb = BITE_CHANCE.get(GRID[r][c],0.0) if a=="FISH" else 0.0
    for bite,pbp in ((True,pb),(False,1-pb)):
        if pbp==0: continue
        for tide,ptp in ((True,TIDE_CHANCE),(False,1-TIDE_CHANCE)):
            nr,nc,nh,ld=L._advance(r,c,h,a,bite,tide)
            res.append((pbp*ptp,(nr,nc,nh,ld)))
    return res
V={}  # V[t][(r,c,h)]
pol={}
cells=[(r,c) for r in range(ROWS) for c in range(COLS) if is_water(r,c)]
prev={(r,c,h):0.0 for r,c in cells for h in range(HOLD_CAPACITY+1)}
for t in range(1,STEPS_PER_DAY+1):
    cur={}
    for (r,c) in cells:
        for h in range(HOLD_CAPACITY+1):
            best=None
            for a in ACTIONS:
                v=sum(p*(ld+prev[(nr,nc,nh)]) for p,(nr,nc,nh,ld) in outcomes(r,c,h,a))
                if best is None or v>best[0]+1e-12: best=(v,a)
            cur[(r,c,h)]=best[0]; pol[(r,c,h,t)]=best[1]
    prev=cur
print("expected from start:",prev[(*START,0)])
import json
ref=json.load(open("train-output.json"))
m=sum(play_day(pol,d)[0] for d in ref["days"])/len(ref["days"])
print("train mean",m,"ratio",m/ref["angkol_mean"])
m2=sum(play_day(pol,d)[0] for d in range(1000,6000))/5000
print("fresh seeds mean",m2,"ratio",m2/ref["angkol_mean"])
export_main(pol)

"""Mechanism check only. Fixed equal scores, no training or market data."""
import csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.exp011 import decay, MEAN, HORIZON

out=Path('experiments/results/EXP-011')
torch.set_num_threads(1)
def nearest(x,w):
    return (2*x@w.T-(w*w).sum(1)).argmax(1)

# Chris Pitcher's batch SOM, smaller fixed 10x10 grid.
x=np.random.default_rng(0).dirichlet(np.ones(10),10000)
grid=np.indices((10,10)).reshape(2,-1).T
g2=((grid[:,None]-grid[None])**2).sum(-1)
v=np.linalg.svd(x[:5000]-x.mean(0),full_matrices=False)[2]
w=x.mean(0)+(grid/9-.5)@(v[:2]*2*x.std(0).mean())
for sigma in np.geomspace(10/3,.7,30):
    idx=nearest(x,w)
    total=np.zeros_like(w)
    np.add.at(total,idx,x)
    h=np.exp(-g2/(2*sigma*sigma))
    w=(h@total)/(h@np.bincount(idx,minlength=100))[:,None]
p=np.array(list(map(decay,range(HORIZON))))
fig,ax=plt.subplots(1,2,figsize=(9,3.45),layout='constrained')
ax[0].plot(p,label='C, D',color='#007564')
ax[0].axhline(MEAN,ls='--',label='B',color='#aa4800')
ax[0].set(xlabel='Interaction',ylabel='Replacement probability',ylim=(0,1.05))
ax[0].legend()
with (out/'fixed.csv').open('w',newline='') as f,(out/'counts.csv').open('w',newline='') as g:
    writer=csv.writer(f)
    writer.writerow('seed arm replacement cells entropy_nats mean_tv_from_equal paired_tv mean_hhi saturation'.split())
    for seed in range(3):
        coin,sampler=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
        u=coin.random(HORIZON)
        samples=sampler.dirichlet(np.ones(10),HORIZON)
        for arm,prob in zip('ABCD',[0,MEAN,p,p]):
            mask=u<prob
            a=np.where(mask[:,None],samples,.1)
            if arm=='A':
                a=torch.softmax(.1*torch.randn(HORIZON,10,generator=torch.Generator().manual_seed(seed)),1).numpy()
            assert np.allclose(a.sum(1),1) and a.min()>=0
            count=np.bincount(nearest(a,w),minlength=100)
            csv.writer(g).writerow([seed,arm,*count])
            q=count[count>0]/HORIZON
            tv=abs(a-.1).sum(1)/2
            writer.writerow([seed,arm,mask.mean(),len(q),-q@np.log(q),tv.mean(),
                             abs(a[::2]-a[1::2]).sum(1).mean()/2,(a*a).sum(1).mean(),(a.max(1)>=.99).mean()])
            if arm!='D':
                ax[1].plot(np.arange(500,HORIZON,1000),tv.reshape(-1,1000).mean(1),
                           color=dict(A='#36468b',B='#aa4800',C='#007564')[arm],
                           label=('C, D' if arm=='C' else arm) if seed==0 else None)
ax[1].set(xlabel='Draw (1,000-draw bins)',ylabel='Mean TV from equal weights',ylim=(0,.4))
ax[1].legend(ncol=3,loc='center',fontsize=8)
fig.suptitle('Fixed equal logits  /  sampling check only, no policy updates')
fig.savefig(out/'mechanism.png',dpi=190)

# Same cell ordering and colour scale across arms.
rows=list(csv.reader((out/'counts.csv').read_text().splitlines()))
fig,axes=plt.subplots(1,3,figsize=(9,3.4),layout='constrained')
from matplotlib.colors import LogNorm
for axis,arm,label in zip(axes,'ABC',['A  Gaussian','B  Constant','C / D  Decay']):
    counts=np.array([r[2:] for r in rows if r[1]==arm],float).mean(0).reshape(10,10)
    im=axis.imshow(counts/20000,norm=LogNorm(1/60000,1),cmap='viridis')
    axis.set(xticks=[],yticks=[],title=label)
fig.colorbar(im,ax=axes,label='Fraction of draws')
fig.suptitle('Shared map at equal logits  /  three seeds, white cells unvisited')
fig.savefig(out/'coverage.png',dpi=190)

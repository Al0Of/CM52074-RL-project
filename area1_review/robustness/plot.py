"""Optional figure rebuild with matplotlib. Run after study.py on a results directory."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

folder = Path(sys.argv[1])
p = pd.read_csv(folder/'paths.csv')
s = pd.read_csv(folder/'sensitivity.csv')
navy,teal,red = '#18304d','#007d71','#c05025'
plt.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,
                     'xtick.color':navy,'ytick.color':navy,'font.size':11})
fig,axs = plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(top=.72,bottom=.23,left=.08,right=.97,wspace=.31)
fig.text(.045,.895,'How missing prices distort portfolio value',fontsize=22,weight='bold')
fig.text(.045,.815,'Synthetic decline of 0.5% per day   /   10 initially equal holdings   /   No trades',fontsize=12)
a,b=axs
for ax in axs:
    ax.grid(axis='y',color='#dce4e9')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
x=p.query("path=='fall' and -5<=offset<=46")
a.axvspan(0,39,color='#f9eae2')
for col,label,color in [('complete','Complete',teal),('filled','Forward-filled',red)]:
    a.plot(x.offset,x[col],label=label,color=color,lw=2.7)
a.set(title='40-day gap affecting eight assets',xlabel='Trading days from first missing price',ylabel='Portfolio value (initial = 100)')
a.legend(frameon=False,loc='lower left',fontsize=9)
for count,color in [(8,red),(3,navy),(1,teal)]:
    y=s.query("path=='fall' and assets==@count")
    b.plot(y.gap,y.peak_abs_error_pct,'o-',color=color,lw=2,ms=5)
    v=y.peak_abs_error_pct.iloc[-1]
    b.text(41,v,f'{count}  •  {v:.1f}%',va='center',color=color,fontsize=10)
b.set(title='Peak overstatement by assets affected',xlim=(-1,54),ylim=(0,20),
      xlabel='Missing trading days',ylabel='Error vs complete value (%)',xticks=[1,5,10,20,40])
fig.text(.045,.055,'Prices resume on day 40. The portfolio values converge immediately, concentrating the missed decline into one return.',fontsize=10)
fig.savefig(folder/'valuation.png',dpi=170)

import time
from pathlib import Path
import torch
from experiments import diagnose as d
from experiments.exp011 import make,MEAN
d.ROOT=Path('../../CM52074-EXP003')
torch.set_num_threads(1)
market,data=d.development()
print(MEAN,data['features'])
for arm in 'ABCD':
    env=market._make_env(market.X_splits[0],market.Y_splits[0])
    env._reward.scale=data['reward']['scale']
    s=d.reset(env)
    a=make(arm,0,len(data['features']))
    start=time.perf_counter()
    for i in range(96):
        if i==64: warm=time.perf_counter()
        w,pi,p,b=a.behave(s)
        ns,r,done=d.advance(env,s[0],w)
        a.store(s,w,r['reward'],ns,False)
        assert (a.replay_buffer.buffer[-1][1]==w).all()
        a.update()
        s=ns
    print(arm,a.update_counts(),time.perf_counter()-start,time.perf_counter()-warm)

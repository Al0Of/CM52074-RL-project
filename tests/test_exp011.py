import random
import numpy as np
import torch
from experiments.exp011 import EPOCH, MEAN, decay, make, checkpoint, restore
from scripts.TD3 import AgentConfig, build_agent

def test_schedule_and_replay():
    s = (np.zeros(10,'f'), np.zeros((7,50),'f'))
    assert decay(EPOCH-1)==1 and decay(EPOCH)==.95 and decay(100*EPOCH)==.01
    assert abs(MEAN-.7419025137871968)<1e-12
    for arm in 'ABCD':
        a=make(arm,0,5)
        a.t=EPOCH-1
        init=checkpoint(a)
        prev=a.select_action(s,False)
        w,pi,p,b=a.behave(s)
        assert np.allclose(pi,prev) and (w>=0).all() and np.isclose(w.sum(),1)
        if arm in 'CD':
            assert p==1 and b and not np.allclose(pi,w)
        if arm=='A':
            assert p==0 and not b
        a.store(s,w,1.,(w,s[1]),False)
        assert np.array_equal(w,a.replay_buffer.buffer[-1][1])
        snap=checkpoint(a)
        nextw=a.behave(s)[0]
        r=random.random()
        copy=restore(snap)
        assert copy.t==EPOCH and copy.arm==arm and len(copy.replay_buffer)==1
        assert np.array_equal(copy.behave(s)[0],nextw) and random.random()==r
        other=restore(init)
        noise=other.target_noise((10,))
        assert torch.equal(noise,a.target_noise((10,)))
        assert np.array_equal(other.behave(s)[0],w)

def test_actor_objective():
    s=(torch.zeros(4,10),torch.randn(4,7,10,5))
    original=build_agent(10,5,AgentConfig.td3('logit',seed=0,device='cpu'))
    loss=original.update_actor(s)
    assert make('C',0,5).update_actor(s)==loss
    d=make('D',0,5)
    assert torch.isclose(d.actor_penalty(torch.eye(3),None)[0],torch.tensor(-.1))
    assert d.update_actor(s)<loss

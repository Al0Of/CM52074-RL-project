"""Read committed code only, no notebook execution or market inputs."""
import subprocess,sys,types
import torch,numpy as np

def load(name):
    path='scripts/'+name+'.py'
    src=subprocess.check_output(['git','show','fc786f1:'+path])
    mod=types.ModuleType('audit_'+name)
    sys.modules[mod.__name__]=mod
    exec(compile(src,path,'exec'),mod.__dict__)
    return mod

torch.set_num_threads(1)
m=load('ModelsAttention')
t=load('TD3')
try:
    t.AgentConfig.td3(exploration_eps=1)
except TypeError as e:
    print(e)
else:
    raise AssertionError
kw=t.DDPG_NOTEBOOK_MODEL_KWARGS
a=t.Agent(m.Actor(F=5,num_stocks=10,**kw),
          [m.Critic(F=5,num_stocks=10,**kw) for _ in range(2)],
          t.AgentConfig.td3('logit'),num_assets=10,replay_buffer=t.ReplayBuffer())
s=(np.zeros(10,'f'),np.zeros((7,50),'f'))
a.set_exploration_std(0)
print(a.exploration_std,a.exploration_eps)
assert a.exploration_eps==.1
pi=a.select_action(s,False)
a.exploration_eps=0
assert np.array_equal(pi,a.select_action(s,True))
a.exploration_eps=1
w=a.select_action(s,True)
assert np.isclose(w.sum(),1) and min(w)>=0 and not np.array_equal(w,pi)
assert np.array_equal(pi,a.select_action(s,False))
for _ in range(65):
    a.store(s,w,0.,(w,s[1]),False)
    a.update()
print(a.update_counts())
assert a.actor_updates==1

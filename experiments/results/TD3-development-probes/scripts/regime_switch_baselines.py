import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from tests.synthetic_envs import RegimeSwitchEnv
def run(policy, seeds=(100, 101, 102)):
    rs = []
    for sd in seeds:
        env = RegimeSwitchEnv(seed=sd); obs = env.reset(); done = False; prev = np.zeros(3)
        while not done:
            winner = int(np.argmax(obs.reshape(7, 3, 5)[-1, :, 0]))
            a = policy(winner, prev); obs, r, done, _ = env.step(a); rs.append(r); prev = a
    return np.mean(rs)
onehot = lambda i: np.eye(3)[i]
print("follow the winner (one-hot): %.3f" % run(lambda w, p: onehot(w)))
print("equal weights, never trade : %.3f" % run(lambda w, p: np.ones(3) / 3))
print("buy first winner and hold  : %.3f" % run(lambda w, p: onehot(w) if p.sum() == 0 else p))

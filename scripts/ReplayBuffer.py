import numpy as np
import torch
import random

# Replay Buffer: stores [state,action,reward,next_state,done]
class ReplayBuffer:
    def __init__(self, capacity=10_000):
        self.buffer = []
        self.capacity = capacity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def add(self, transition):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        return (
            self.state_to_tensor(zip(*s)),
            torch.tensor(np.array(a), dtype=torch.float32, device=self.device),
            torch.tensor(np.array(r), dtype=torch.float32, device=self.device),
            self.state_to_tensor(zip(*s_next)),
            torch.tensor(np.array(done), dtype=torch.float32, device=self.device),
        )

    def __len__(self):
        return len(self.buffer)

    def state_to_tensor(self, state):
        prev_action, obs = state
        if isinstance(obs, tuple):
            O, = prev_action[0].shape
            W,Temp = obs[0].shape
            F = Temp//O
            obs = torch.tensor(np.array(obs), dtype=torch.float32).reshape(-1, W, O, F)
            prev_action = torch.tensor(np.array(prev_action), dtype=torch.float32).reshape(-1, O)
        else:
            O, = prev_action.shape
            W,Temp = obs.shape
            F = Temp//O
            obs = torch.tensor(obs, dtype=torch.float32).reshape(-1, W, O, F)
            prev_action = torch.tensor(prev_action, dtype=torch.float32).reshape(-1, O)
        state = (prev_action.to(self.device), obs.to(self.device))
        return state

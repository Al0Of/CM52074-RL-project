# CM52074-RL-project
Project for the CM52074 Reinforcement Learning 1 group project (graded assessment)

Action_t = $E = mc^2$ [w_1,w_2,...,w_n] corresponds to portfolio weighting, so sum(Action_t) = 1. w_n represents cash weighting. 
State_t = {t,Action_(t-1)}
Observation = 

Spread = constant * abs(Action_t - Action_(t-1)).sum(). Spread changes problem from standard ML to RL, as penalizating change in action requires prediction of future rewards for optimal policy (let only market orders be taken, as simulating limit orders not practical). 
Reward = 

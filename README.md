# CM52074-RL-project
Project for the CM52074 Reinforcement Learning 1 group project (graded assessment)

The action ($\vec{A_{t}}$) at timestep t is defined as $\vec{A_{t}} = (w_{t1}, w_{t2}, \ldots, w_{tn})$, and corresponds to the portfolio weighting, so $\sum_{i=1}^{n}{w_{ti}} = 1$. $w_{tn}$ represents the cash weighting at t. 

The state ($S_t$) can be uniquely identified by $ S_t =${$t,\vec{A_{t-1 }}$}. The continuous portfolio weights prevents a Q-table storing each state, so the problem cannot be solved by a tableau method. 

The observation ($\vec{O_t}$) is $\vec{O_t} = (\hat{F_{t-W+1}}, \hat{F_{t-W+2}}, \ldots, \hat{F_{t}})$, where $\hat{F_{t}}$ are the features of each stock at timestep t. The observation window is of size W.

Reward is log return of the portfolio, such that the percentage change is additive, subtracted by order spread. Dealer fees can be added for additional realism.

Spread = $c\sum_{i=1}^{n}{|w_{ti}-w_{(t-1)i}|}$, where c is a constant to tune the spread cost. Spread changes problem from standard ML to RL, as penalizating change in action requires prediction of future rewards for optimal policy (let only market orders be taken, as simulating limit orders not practical). 


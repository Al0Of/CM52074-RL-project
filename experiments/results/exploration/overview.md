Intro --------------
Trained DDPG, TD3, and SAC for 50 EPOCH, and tracked training/eval reward + exploration
--------------------

Hyperparameters -----
EPOCHS = 50
SEED = 0
MODEL = dict(channels=16, embedding_dim=32, hidden_dim=32,
             num_heads=4, num_attention_layers=0)
device = "cpu"
BATCH_SIZE = 32
exploration_std=0.1
actor_lr=1e-4, critic_lr=1e-3, batch_size=BATCH_SIZE, gamma=0.99,
                        exploration_std=exploration_std, seed=SEED, device=device)
DDPG = AgentConfig.ddpg(actor_lr=1e-4, critic_lr=1e-3, batch_size=BATCH_SIZE, gamma=0.99,
                        exploration_std=exploration_std, seed=SEED, device=device)
TD3  = AgentConfig.td3(actor_lr=1e-4, critic_lr=1e-3, batch_size=BATCH_SIZE, gamma=0.99,
                        exploration_std=exploration_std, seed=SEED, device=device)
SAC  = SACConfig(actor_lr=1e-4, critic_lr=1e-3, batch_size=BATCH_SIZE, seed=SEED, device=device)
-----------------------

Results ---------------
<img width="1171" height="1091" alt="exploration" src="https://github.com/user-attachments/assets/26ac1208-5696-424d-8953-dc3c4b115620" />
Sac clearly appears to explore the most. While DDPG and TD3 converge upon the same static result, SAC begins to converge in episodes (17-33), 
then gets optimized to over-explore, never exploiting.  
<img width="1389" height="490" alt="longRun" src="https://github.com/user-attachments/assets/cb2db367-22e9-4257-b04d-00e29a976a82" />
DDPG and TD3 converge in ~4 episodes, and DDPG just proceeds to get slightly worse. SAC takes much longer, reaching its peak in ~17 episodes before over-exploring again.
-----------------------

Suggestion: Add a mechanism for SAC to weaken its exploration over time so it can learn to exploit.

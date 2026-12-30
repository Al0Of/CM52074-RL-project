SEED = 0 
MODEL = dict(channels=32, embedding_dim=64, hidden_dim=64,
             num_heads=4, num_attention_layers=0)
device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64 
actor_lr = 1e-4 
critic_lr = 1e-3
gamma = 0.99
annealing=0.9
EPOCHS = 48

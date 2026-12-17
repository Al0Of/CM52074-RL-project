import torch
import torch.nn as nn
import torch.nn.functional as F

# State is (prev_action,observation). Actor is StateToAction, and Critic uses StateToAction architecture to fuse action with state
# B-batch_size, W=window_size, O=candidate_stock_count, F=feature_count
class StateToAction(nn.Module):
    def __init__(self, O,F, hidden_channels=8, hidden_dim=16):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(F, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.dnn1 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )


        self.dnn2 = nn.Sequential(
            nn.Linear(2 * O, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, O),
        )

    def forward(self, state):
        prev_action, obs = state
        B, W, O, F = obs.shape
        obs = obs.permute(0, 2, 3, 1)  # [B, O, F, W]
        obs = obs.reshape(B * O, F, W) # [B*O, F, W]

        x = self.conv(obs)           # [B*O, hidden_channels, W]
        x = self.pool(x).squeeze(-1) # [B*O, hidden_channels]
        x = self.dnn1(x)             # [B*O, 1]

        x = x.reshape(B, O)          # [B, O]
        x = torch.cat([x,prev_action], dim=-1)  # [B, 2*O]
        x = self.dnn2(x) # [B, O]
        return x

class Critic(nn.Module):
    def __init__(
        self,
        O,
        F,
        conv_channels=8,
        conv_hidden_dim=16,
        dnn_hidden_dim=16,
    ):
        super().__init__()
        self.conv_model = StateToAction(
            O=O,
            F=F,
            hidden_channels=conv_channels,
            hidden_dim=conv_hidden_dim,
        )

        self.dnn = nn.Sequential(
            nn.Linear(2 * O, dnn_hidden_dim),
            nn.ReLU(),
            nn.Linear(dnn_hidden_dim, dnn_hidden_dim),
            nn.ReLU(),
            nn.Linear(dnn_hidden_dim, 1),
        )

    def forward(self, state,action):
        z = self.conv_model(state)       # [B, O]
        x = torch.cat([action,z], dim=-1)  # [B, 2*O]
        value = self.dnn(x)               # [B, 1]

        return value.squeeze(-1)            # [B]

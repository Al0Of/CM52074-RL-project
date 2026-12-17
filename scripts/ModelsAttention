import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossStockAttention(nn.Module):
    def __init__(
        self,
        embedding_dim=32,
        num_heads=4,
        dropout=0.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm2 = nn.LayerNorm(embedding_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, 2 * embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Pre-normalized attention
        residual = x
        x_norm = self.norm1(x)

        attn, _ = self.attention(
            x_norm,
            x_norm,
            x_norm,
            need_weights=False,
        )

        x = residual + attn

        # Feed-forward block
        x = x + self.ffn(self.norm2(x))

        return x

class ResidualBlock(nn.Module):
    def __init__(self, channels, dropout=0.0):
        super().__init__()

        self.conv1 = nn.Conv1d(
            channels, channels,
            kernel_size=3, padding=1
        )

        self.conv2 = nn.Conv1d(
            channels, channels,
            kernel_size=3, padding=1
        )

        self.dropout = nn.Dropout1d(dropout)

    def forward(self, x):
        residual = x

        x = F.gelu(self.conv1(x))
        x = self.dropout(x)
        x = self.conv2(x)

        return F.gelu(x + residual)

class TemporalEncoder(nn.Module):
    def __init__(
        self,
        F_in,
        num_stocks,
        channels=16,
        embedding_dim=16,
        num_heads=2,
        num_attention_layers=1,
        dropout=0.0,
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                F_in, channels,
                kernel_size=5,
                stride=2,
                padding=2,
            ),
            nn.GELU(),
        )

        self.res_blocks = nn.Sequential(
            ResidualBlock(channels, dropout),
            ResidualBlock(channels, dropout),
        )

        self.proj = nn.Linear(
            2 * channels, embedding_dim
        )

        # Attention
        self.attention_layers = nn.ModuleList([
            CrossStockAttention(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            for _ in range(num_attention_layers)
        ])

    def forward(self, obs, stock_ids=None):
        B, W, O, F_in = obs.shape

        x = obs.permute(0, 2, 3, 1)
        x = x.reshape(B * O, F_in, W)

        x = self.stem(x)
        x = self.res_blocks(x)

        # Preserve recent information
        x_avg = x.mean(dim=-1)
        x_last = x[:, :, -1]

        x = torch.cat([x_avg, x_last], dim=-1)

        x = self.proj(x)
        x = x.reshape(B, O, -1)

        for layer in self.attention_layers:
            x = layer(x)

        return x

class Actor(nn.Module):
    def __init__(
        self,
        F,
        num_stocks,
        channels=16,
        embedding_dim=32,
        hidden_dim=32,
        num_heads=4,
        num_attention_layers=0,
        dropout=0.0,
    ):
        super().__init__()

        self.encoder = TemporalEncoder(
            F_in=F,
            num_stocks=num_stocks,
            channels=channels,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_attention_layers=num_attention_layers,
            dropout=dropout,
        )

        self.actor = nn.Sequential(
            nn.Linear(2 * embedding_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, stock_ids=None):
        prev_action, obs = state

        z = self.encoder(obs, stock_ids)

        B, O, C = z.shape

        market = z.mean(dim=1, keepdim=True)
        market = market.expand(-1, O, -1)

        prev = prev_action.unsqueeze(-1)

        prev_mean = prev_action.mean(
            dim=1, keepdim=True
        ).unsqueeze(-1).expand(-1, O, -1)

        x = torch.cat(
            [z, market, prev, prev_mean],
            dim=-1
        )

        action_change = self.actor(x).squeeze(-1)
        return action_change + prev_action

class Critic(nn.Module):
    def __init__(
        self,
        F,
        num_stocks,
        channels=16,
        embedding_dim=32,
        hidden_dim=32,
        num_heads=4,
        num_attention_layers=0,
        dropout=0.0,
    ):
        super().__init__()

        self.encoder = TemporalEncoder(
            F_in=F,
            num_stocks=num_stocks,
            channels=channels,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_attention_layers=num_attention_layers,
            dropout=dropout,
        )

        self.phi = nn.Sequential(
            nn.Linear(embedding_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        self.rho = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action, stock_ids=None):
        prev_action, obs = state

        z = self.encoder(obs, stock_ids)

        prev = prev_action.unsqueeze(-1)
        act = action.unsqueeze(-1)

        x = torch.cat([z, prev, act], dim=-1)

        x = self.phi(x)

        # Global portfolio representation
        x = x.mean(dim=1)

        return self.rho(x).squeeze(-1)

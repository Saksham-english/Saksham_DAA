import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. Model configuration
# ==========================================

vocab_size = 16932
block_size = 128

embedding_dim = 256
num_heads = 4
num_layers = 4
dropout = 0.1


# ==========================================
# 2. Self-Attention
# ==========================================

class SelfAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

    def forward(self, x):

        # Causal mask prevents the model
        # from looking at future tokens.

        seq_len = x.size(1)

        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device),
            diagonal=1
        ).bool()

        output, _ = self.attention(
            x, x, x,
            attn_mask=mask
        )

        return output


# ==========================================
# 3. Feed Forward Network
# ==========================================

class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 4. Transformer Block
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.attention = SelfAttention()

        self.ln2 = nn.LayerNorm(embedding_dim)
        self.feed_forward = FeedForward()

    def forward(self, x):

        # Attention + residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward + residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x


# ==========================================
# 5. GPT Model
# ==========================================

class SakshamDAA(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim
        )

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock()
                for _ in range(num_layers)
            ]
        )

        # Final normalization
        self.ln_final = nn.LayerNorm(embedding_dim)

        # Convert hidden representation
        # back into vocabulary probabilities
        self.output = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, idx, targets=None):

        batch_size, seq_len = idx.shape

        # Token embeddings
        token_emb = self.token_embedding(idx)

        # Position IDs
        positions = torch.arange(
            seq_len,
            device=idx.device
        )

        # Position embeddings
        position_emb = self.position_embedding(positions)

        # Combine them
        x = token_emb + position_emb

        # Transformer
        x = self.blocks(x)

        # Final normalization
        x = self.ln_final(x)

        # Vocabulary logits
        logits = self.output(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(
                logits,
                targets
            )

        return logits, loss
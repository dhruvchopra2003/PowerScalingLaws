import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        # Defines the parameters (layers)
        super().__init__()
        assert (
            d_model % n_heads == 0
        )  # Ensure the model dimension is divisible by the number of heads
        # Each head gets equal dimensions: head_dim = d_model // n_heads

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(
            d_model, 3 * d_model
        )  # Linear layer to compute queries, keys, and values
        #  X -> Q, K, V
        # INstead of doing 3 separate linear layer, we do one big projection and split

        self.proj = nn.Linear(d_model, d_model)  # Output projection layer
        # THis mixes the heads back together after attention is computed

    def forward(self, x):
        # Used to define the computation (dataflow)

        # First we unpack the shape
        B, T, C = x.shape

        # Create Q, K, V -> Query, key, value
        qkv = self.qkv(x)  # (B, T, 3 * C)
        q, k, v = qkv.chunk(3, dim=-1)  # Split into 3 tensors along the last dimension

        # Convert to a multi-head format:
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(
            1, 2
        )  # (B, n_heads, T, head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(
            1, 2
        )  # (B, n_heads, T, head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(
            1, 2
        )  # (B, n_heads, T, head_dim)

        # why do we transpose? we want the head dimension to be before the sequence length for easier attention computation
        # Coz attention does: QK^T
        # We want multiplication over the last two dims: (head_dim) x (head_dim)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # k.transpose(-2, -1) swaps the last two dims of k. This is needed for the matrix multiplication with q to compute attention scores.

        # after the matrix multiplicatio, the attention scores have shape (B, n_heads, T, T)
        # Every token attends to every other token including self

        # 6. Causal mask: prevents token i from seeing token j if j > i
        mask = torch.tril(torch.ones(T, T, device=x.device))
        att = att.masked_fill(
            mask == 0, float("-inf")
        )  # Mask out future tokens by setting their attention scores to -inf

        # softmax
        att = torch.softmax(
            att, dim=-1
        )  # softmax over the last dimension to get attention weights sum to be 1

        # Applying attention to Values (V)

        y = att @ v  # (B, n_heads, T, head_dim)
        # Shape is (B, heads, T, head_dim) because we are summing over the attended tokens (the last dimension of att and the second to last dimension of v)

        # COmbine the heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        # Why contiguous? because transpose changes the memory layout..... .view() requires contiguous memory

        return self.proj(y)

        # proj is a linear layer that mixes the heads back together and produces the final output of the attention block with the same dimension as the input (d_model)


class MLP(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),  # Expand the dimension
            nn.GELU(),  # Non-linearity
            nn.Linear(4 * d_model, d_model),  # Project back to original dimension
        )

    def forward(self, x):
        return self.net(x)


# Transformer trick: Expand -> non-linearity -> compress
# Acts like channel mixing


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)  # Token embedding layer
        self.pos_emb = nn.Parameter(
            torch.zeros(1, 1024, d_model)
        )  # Positional embedding

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(
            d_model, vocab_size, bias=False
        )  # Output head to predict next token

    def forward(self, idx):
        B, T = idx.shape

        tok = self.token_emb(idx)
        pos = self.pos_emb[:, :T, :]

        x = tok + pos

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(
            x
        )  # logits are the unnormalized probabilities for the next token in the sequence, with shape (B, T, vocab_size)

        return logits


# Temporary to verify parameter counting
if __name__ == "__main__":
    model = GPT(vocab_size=5000, d_model=128, n_heads=4, n_layers=2)

    n_params = sum(p.numel() for p in model.parameters()) # numel() gives number of elements in a tensor
    print(f"Number of parameters: {n_params}")

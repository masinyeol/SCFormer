import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange

# -----------------
# Conditional Dropout Module
# -----------------
class ConditionalDropout(nn.Module):
    def __init__(self, drop_rate=0.2):
        super().__init__()
        self.drop_rate = drop_rate

    def forward(self, cond):
        if not self.training or self.drop_rate == 0.0:
            return cond
        mask = torch.rand_like(cond) > self.drop_rate
        return cond * mask

# -----------------
# Positional Encoding
# -----------------
class PositionalEncoding(nn.Module):
    def __init__(self, seq_len, d_model) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.pe = nn.Parameter(torch.zeros(1, seq_len, d_model))

    def forward(self, x):
        return x + self.pe

# -----------------
# Adaptive Layer Normalization (AdaLayerNorm)
# -----------------
class AdaLayerNorm(nn.Module):
    def __init__(self, d_model, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(cond_dim, d_model * 2)

    def forward(self, x, cond):
        scale, shift = self.fc(cond).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift

# -----------------
# DiT Transformer Block
# -----------------
class DiTBlock(nn.Module):
    def __init__(self, d_model, num_heads, ff_ratio, cond_dim, dropout=0.5):
        super().__init__()
        self.adaln1 = AdaLayerNorm(d_model, cond_dim)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.adaln2 = AdaLayerNorm(d_model, cond_dim)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ff_ratio),
            nn.GELU(),
            nn.Linear(d_model * ff_ratio, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, cond):
        x = x + self.attn(
            self.adaln1(x, cond),
            self.adaln1(x, cond),
            self.adaln1(x, cond)
        )[0]
        x = x + self.ffn(self.adaln2(x, cond))
        return x
class ClsHead(nn.Sequential):
    def __init__(self, linear_in, nCls):
        super().__init__(
            nn.Flatten(),
            nn.Linear(linear_in, nCls),
            nn.LogSoftmax(dim=1)
        )

# -----------------
# Scale Graph Attention Network
# -----------------
class ScaleGAT(nn.Module):
    def __init__(self, in_dim, out_dim, num_branches, num_heads=4, dropout=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.num_branches = num_branches
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.a = nn.Parameter(torch.Tensor(1, num_heads, 2 * out_dim))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, x):
        B = x.shape[0]
        h = self.W(x).view(B, self.num_branches, self.num_heads, self.out_dim).transpose(1, 2)
        h_i = h.unsqueeze(3)
        h_j = h.unsqueeze(2)
        cat = torch.cat([h_i.expand(-1, -1, -1, self.num_branches, -1),
                         h_j.expand(-1, -1, self.num_branches, -1, -1)], dim=-1)
        e = self.leaky_relu((cat * self.a).sum(dim=-1))
        attn = F.softmax(e, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, h).mean(dim=1)
        return out
# -----------------
# DiT Transformer
# -----------------
class DiTTransformer(nn.Module):
    def __init__(self, seq_len, d_model, num_heads, ff_ratio, cond_dim, num_layers=4, dropout=0.5):
        super().__init__()
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len + 1, d_model))
        print(d_model, num_heads)
        self.dropout = nn.Dropout(dropout)
        print(num_layers)
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, ff_ratio, cond_dim, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, cond):
        B = x.shape[0]
        x = torch.cat((self.cls_embedding.expand(B, -1, -1), x), dim=1)
        cls_cond = torch.zeros(B, 1, cond.shape[-1], device=cond.device, dtype=cond.dtype)
        cond = torch.cat((cls_cond, cond), dim=1)
        x = x + self.pos_embedding
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, cond)
        return self.norm(x[:, 0])
# -----------------
# PatchCNN Module
# -----------------
class PatchCNN(nn.Module):
    def __init__(self, f1=16, kernel_size=64, D=2, pooling_size1=8, pooling_size2=8, dropout_rate=0.3, number_channel=22, emb_size=40):
        super().__init__()
        f2 = D * f1
        self.cnn_module = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel_size), (1, 1), padding='same', bias=False),  # [batch, 22, 1000]
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f2, (number_channel, 1), (1, 1), groups=f1, padding='valid', bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, pooling_size1)),
            nn.Dropout(dropout_rate),
            nn.Conv2d(f2, f2, (1, 16), padding='same', bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, pooling_size2)),
            nn.Dropout(dropout_rate),
        )
        self.projection = nn.Sequential(
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x):
        b, _, _, _ = x.shape
        x = self.cnn_module(x)
        x = self.projection(x)
        return x

# -----------------
# Encoder selection: EEGNet, IFNet, or PatchCNN
# -----------------
class MCT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_type = config.get("encoder_choice", "eegnet").lower()
        B = int(config['num_branches'])  # e.g. 4
        base_F = config['base_F']  # e.g. 9
        base_C = config.get('max_C', 250)  # e.g. 250

        # Prepare branch parameters
        self.F = [base_F] * B
        self.C1 = [int(round(base_C / (2 ** (B - 1 - i)))) for i in range(B)]

        for k, v in config.items():
            setattr(self, k, v)
        self.cond_dim = int(self.cond_dim)
        # Cond dropout
        self.cond_dropout = ConditionalDropout(self.cond_dropout)
        self.num_branches = int(self.num_branches)
        self.nhead = int(self.nhead)

        # Encoder selection
        if self.encoder_type == 'ifnet':
            self.branch_encoder = nn.ModuleList([
                nn.Sequential(
                    IFNetEncoder(self.nCh, self.nTime, self.F, self.C, self.radix, self.P, self.dropout),
                ) for _ in range(B)
            ])
        elif self.encoder_type == 'patchcnn':
            self.branch_encoder = nn.ModuleList([
                nn.Sequential(
                    PatchCNN(f1=self.F[i], kernel_size=self.C1[i], D=self.eeg1_D, pooling_size1=self.eeg1_pooling_size1, 
                    pooling_size2=self.eeg1_pooling_size2, dropout_rate=self.eeg1_dropout_rate, number_channel=self.nCh, emb_size=self.emb_size)
                ) for i in range(B)
            ])
        else:  # Default to EEGNet
            self.branch_encoder = nn.ModuleList([
                nn.Sequential(
                    CNNEncoder(self.nCh, self.F[i], self.C1[i], self.C2, self.D, self.P1, self.P2, self.Pc)
                ) for i in range(B)
            ])

        # Conditioning
        self.cond_emb = nn.Parameter(torch.randn(B, self.cond_dim))  # (Br,cond_dim)
        fuse_in = self.cond_dim * (B + 1) + self.cond_dim * B
        self.cond_fuse = nn.Sequential(
            nn.Linear(fuse_in, self.cond_dim * B),
            nn.ReLU(),
            nn.Linear(self.cond_dim * B, self.cond_dim * B)
        )

        self.scale_gnn = ScaleGAT(self.cond_dim, self.cond_dim, B, num_heads=B, dropout=self.Pt)

        # Transformer
        dummy = torch.randn(1, 1, self.nCh, self.nTime)
        tok = self.branch_encoder[0](dummy)  # (1,T,d)
        self.token_len = tok.size(1)
        concat_d = tok.size(2) * B

        self.transformer = DiTTransformer(self.token_len, concat_d, self.nhead, self.ff_ratio, self.cond_dim * B, self.layers, self.Pt)
        self.cls_head = ClsHead(concat_d, self.nCls)

    def forward(self, x):
        B = x.size(0)
        branch_tokens = [encoder(x) for encoder in self.branch_encoder]  # list:(B,T,d)
        tokens = torch.cat(branch_tokens, dim=2)  # (B,T,d*B)

        # Build condition matrices
        global_cond = self.cond_emb.mean(0, keepdim=True).unsqueeze(0).expand(B, self.token_len, -1)
        global_cond = self.cond_dropout(global_cond)

        branch_cond = torch.cat([
            self.cond_dropout(self.cond_emb[i].unsqueeze(0).unsqueeze(1).expand(B, self.token_len, -1))
            for i in range(self.num_branches)
        ], dim=2)

        gnn_nodes = self.cond_emb.unsqueeze(0).expand(B, -1, -1)
        gnn_out = self.scale_gnn(gnn_nodes)
        gnn_cond = torch.cat([
            self.cond_dropout(gnn_out[:, i, :].unsqueeze(1).expand(B, self.token_len, -1))
            for i in range(self.num_branches)
        ], dim=2)

        fused_cond = self.cond_fuse(torch.cat([branch_cond, global_cond, gnn_cond], dim=2))

        # Transformer & Classification
        rep = self.transformer(tokens, fused_cond)
        logits = self.cls_head(rep)

        # Optional scale-consistency self-supervised loss
        vs = [tok.mean(1) for tok in branch_tokens]
        sim_loss = 0.
        for i in range(self.num_branches):
            for j in range(i + 1, self.num_branches):
                sim = F.cosine_similarity(vs[i] / self.tau, vs[j] / self.tau, dim=1)
                sim_loss += -torch.log(torch.sigmoid(sim)).mean()

        sim_loss = sim_loss / (self.num_branches * (self.num_branches - 1) / 2)
        return logits, {"loss": self.ssl_weight * sim_loss}

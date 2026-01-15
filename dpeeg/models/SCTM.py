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
# Adaptive Layer Norm (AdaLayerNorm)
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
# DiT Transformer Block
# -----------------
class DiTBlock(nn.Module):
    def __init__(self, d_model, num_heads, ff_ratio, cond_dim, dropout=0.5, use_ada=True):
        super().__init__()
        self.use_ada = use_ada
        if self.use_ada:
            self.adaln1 = AdaLayerNorm(d_model, cond_dim)
            self.adaln2 = AdaLayerNorm(d_model, cond_dim)
        else:
            self.adaln1 = nn.LayerNorm(d_model)
            self.adaln2 = nn.LayerNorm(d_model)
        
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ff_ratio),
            nn.GELU(),
            nn.Linear(d_model * ff_ratio, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, cond):
        if self.use_ada:
            x = x + self.attn(
                self.adaln1(x, cond),
                self.adaln1(x, cond),
                self.adaln1(x, cond)
            )[0]
        else:
            x = x + self.attn(
                self.adaln1(x),
                self.adaln1(x),
                self.adaln1(x)
            )[0]
        
        if self.use_ada:
            x = x + self.ffn(self.adaln2(x, cond))
        else:
            x = x + self.ffn(self.adaln2(x))
        
        return x

# -----------------
# DiT Transformer
# -----------------
class DiTTransformer(nn.Module):
    def __init__(self, seq_len, d_model, num_heads, ff_ratio, cond_dim, num_layers=4, dropout=0.5, use_ada=True):
        super().__init__()
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len + 1, d_model))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, ff_ratio, cond_dim, dropout, use_ada=use_ada)
            for _ in range(num_layers)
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
# CNN Encoder
# -----------------
class CNNEncoder(nn.Sequential):
    def __init__(self, nCh, F, C1, C2, D, P1, P2, Pc):
        super().__init__(
            nn.Conv2d(1, F, (1, C1), padding="same", bias=False),
            nn.BatchNorm2d(F),
            nn.Conv2d(F, F * D, (nCh, 1), groups=F, bias=False),
            nn.BatchNorm2d(F * D),
            nn.ELU(),
            nn.AvgPool2d((1, P1)),
            nn.Dropout(Pc),
            nn.Conv2d(F * D, F * D, (1, C2), padding="same", groups=F * D, bias=False),
            nn.BatchNorm2d(F * D),
            nn.ELU(),
            nn.AvgPool2d((1, P2)),
            nn.Dropout(Pc),
        )

# -----------------
# Classification Head
# -----------------
class ClsHead(nn.Sequential):
    def __init__(self, linear_in, nCls):
        super().__init__(
            nn.Flatten(),
            nn.Linear(linear_in, nCls),
            nn.LogSoftmax(dim=1)
        )

# -----------------
# Original ScaleGAT (single-layer)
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
        return out  # [B, num_branches, out_dim]

# -----------------
# DeepScaleGAT: Multi-layer GAT with Residuals & MLP
# -----------------
class DeepScaleGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_branches,
                 num_heads=4, dropout: float = 0.5, num_layers: int = 2):
        super().__init__()
        assert num_layers >= 1, "num_layers must be >= 1"
        self.layers = nn.ModuleList()
        self.mlps   = nn.ModuleList()
        self.norms  = nn.ModuleList()
        self.drop   = nn.Dropout(dropout)

        # First layer: in_dim -> hidden_dim
        self.layers.append(ScaleGAT(in_dim, hidden_dim, num_branches, num_heads, dropout))
        self.mlps.append(nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ))
        self.norms.append(nn.LayerNorm(hidden_dim))

        # Middle layers: hidden_dim -> hidden_dim
        for _ in range(num_layers - 2):
            self.layers.append(ScaleGAT(hidden_dim, hidden_dim, num_branches, num_heads, dropout))
            self.mlps.append(nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Last layer: hidden_dim -> out_dim
        if num_layers > 1:
            self.layers.append(ScaleGAT(hidden_dim, out_dim, num_branches, num_heads, dropout))
            self.mlps.append(nn.Sequential(
                nn.LayerNorm(out_dim),
                nn.Linear(out_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ))
            self.norms.append(nn.LayerNorm(out_dim))

    def forward(self, x):
        # x: [B, num_branches, in_dim]
        h = x
        for gat, mlp, norm in zip(self.layers, self.mlps, self.norms):
            h_in = h
            h = gat(h)         # [B, num_branches, hidden/out_dim]
            h = self.drop(h)
            h = mlp(h)
            h = norm(h + h_in)
        return h  # [B, num_branches, out_dim]

# -----------------
# SCT Model integrating DeepScaleGAT
# -----------------
class SCTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        B        = config['num_branches']    # e.g. 4
        base_F   = config['base_F']          # e.g. 9

        # compute lists
        self.F  = [int(base_F)] * int(B)
        base_C = config.get('max_C', 250)
        self.C1 = [int(round(int(base_C) / (2 ** (int(B) - 1 - i)))) for i in range(int(B))]

        for k, v in config.items():
            setattr(self, k, v)

        self.num_branches = len(self.F)
        self.cond_dropout = ConditionalDropout(self.cond_dropout)
        self.use_scale_consistency = True
        self.cnn_encoder = nn.ModuleList([
            nn.Sequential(
                CNNEncoder(self.nCh, self.F[i], self.C1[i], self.C2,
                           self.D, self.P1, self.P2, self.Pc),
                Rearrange("B d 1 t -> B t d")
            ) for i in range(self.num_branches)
        ])

        self.cond_embedding = nn.Parameter(torch.randn(self.num_branches, int(self.cond_dim)))

        self.cond_fuse = nn.Sequential(
            nn.Linear(int(self.cond_dim) * (self.num_branches + 1)
                      + int(self.cond_dim) * self.num_branches,
                      int(self.cond_dim) * self.num_branches),
            nn.ReLU(),
            nn.Linear(int(self.cond_dim) * self.num_branches,
                      int(self.cond_dim) * self.num_branches)
        )

        # Replace single-layer ScaleGAT with multi-layer DeepScaleGAT
        self.scale_gnn = DeepScaleGAT(
            in_dim=int(self.cond_dim),
            hidden_dim=int(self.cond_dim),
            out_dim=int(self.cond_dim),
            num_branches=self.num_branches,
            num_heads=int(self.num_branches),
            dropout=self.Pt,
            num_layers=2
        )

        with torch.no_grad():
            dummy = torch.randn(1, 1, self.nCh, self.nTime)
            tokens = [cnn_encoder(dummy) for cnn_encoder in self.cnn_encoder]
            self.branch_token_num = tokens[0].shape[1]
            d_model = tokens[0].shape[2] * self.num_branches

        use_ada = not ("ada" in self.config.get('mode', ""))
        self.transformer = DiTTransformer(
            self.branch_token_num,
            d_model,
            int(self.nhead),
            self.ff_ratio,
            int(self.cond_dim) * self.num_branches,
            int(self.layers),
            self.Pt,
            use_ada=use_ada
        )
        self.last_head = ClsHead(d_model, self.nCls)
        self.dropout = nn.Dropout(self.Pt)

    def forward(self, x):
        B = x.shape[0]
        branch_tokens = [cnn_encoder(x) for cnn_encoder in self.cnn_encoder]
        x_tokens = torch.cat(branch_tokens, dim=2)

        global_cond = self.cond_embedding.mean(dim=0, keepdim=True)
        global_cond = global_cond.unsqueeze(1).expand(B,
                                     self.branch_token_num,
                                     -1)
        global_cond = self.cond_dropout(global_cond)

        branch_cond_list = [
            self.cond_dropout(
                self.cond_embedding[i]
                .unsqueeze(0).unsqueeze(1)
                .expand(B, self.branch_token_num, -1)
            ) for i in range(self.num_branches)
        ]
        branch_cond = torch.cat(branch_cond_list, dim=2)

        node_feats = self.cond_embedding.unsqueeze(0)
        node_feats = node_feats.expand(B, -1, -1)
        gnn_out = self.scale_gnn(node_feats)

        gnn_cond_list = [
            self.cond_dropout(
                gnn_out[:, i, :]
                .unsqueeze(1)
                .expand(B, self.branch_token_num, -1)
            ) for i in range(self.num_branches)
        ]
        gnn_cond = torch.cat(gnn_cond_list, dim=2)

        if "gnn" in self.config.get('mode', ""):
            gnn_cond = torch.zeros_like(gnn_cond)

        cond_cat = torch.cat([branch_cond, global_cond, gnn_cond], dim=2)
        fused_cond = self.cond_fuse(cond_cat)

        out = self.transformer(x_tokens, fused_cond)
        out = self.last_head(out)

        if "cl" in self.config.get('mode', ""):
            self.use_scale_consistency = False

        if self.use_scale_consistency:
            vs = [torch.mean(token, dim=1) for token in branch_tokens]
            sim_loss = 0
            for i in range(self.num_branches):
                for j in range(i + 1, self.num_branches):
                    sim = F.cosine_similarity(
                        vs[i] / self.tau,
                        vs[j] / self.tau,
                        dim=1
                    )
                    sim_loss += -torch.log(torch.sigmoid(sim)).mean()
            sim_loss = sim_loss / (self.num_branches * (self.num_branches - 1) / 2)
            return out, {'loss': self.ssl_weight * sim_loss}
        else:
            return out, {'loss': 0}

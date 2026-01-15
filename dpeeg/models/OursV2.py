import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from .utils import Conv2dWithNorm, LinearWithNorm
from ..tools.docs import fill_doc

__all__ = ["Ours"]

class PositionalEncoding(nn.Module):
    def __init__(self, seq_len, d_model) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.pe = nn.Parameter(torch.zeros(1, seq_len, d_model))

    def forward(self, x):
        x = x + self.pe
        return x

# -----------------
# Adaptive Layer Normalization (AdaLayerNorm)
# -----------------
class AdaLayerNorm(nn.Module):
    """DiT 中的 Adaptive Layer Normalization，支持 per-token 条件输入"""
    def __init__(self, d_model, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(cond_dim, d_model * 2)  # 生成 scale 与 shift

    def forward(self, x, cond):
        """
        x: (B, seq_len, d_model)
        cond: (B, seq_len, cond_dim)
        """
        scale, shift = self.fc(cond).chunk(2, dim=-1)  # 每个 token 一个 scale 与 shift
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
        # 三次传入相同条件（每个 token 独立的条件）
        x = x + self.attn(
            self.adaln1(x, cond),
            self.adaln1(x, cond),
            self.adaln1(x, cond)
        )[0]
        x = x + self.ffn(self.adaln2(x, cond))
        return x

# -----------------
# DiT Transformer
# -----------------
class DiTTransformer(nn.Module):
    """带 AdaLayerNorm 的 Transformer，支持 per-token 条件 embedding"""
    def __init__(self, seq_len, d_model, num_heads, ff_ratio, cond_dim, num_layers=4, dropout=0.5):
        super().__init__()
        # CLS token 参数
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        # 位置编码（注意：此处位置编码需要覆盖 CLS token 以及后续 token）
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len + 1, d_model))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, ff_ratio, cond_dim, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, cond):
        """
        x: (B, seq_len, d_model)
        cond: (B, seq_len, cond_dim)
        """
        B = x.shape[0]
        # 在 token 序列前添加 CLS token
        x = torch.cat((self.cls_embedding.expand(B, -1, -1), x), dim=1)
        # 为 CLS token 添加条件：这里使用零向量（你也可以设计专门的 CLS 条件参数）
        cls_cond = torch.zeros(B, 1, cond.shape[-1], device=cond.device, dtype=cond.dtype)
        cond = torch.cat((cls_cond, cond), dim=1)

        x = x + self.pos_embedding
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, cond)
        return self.norm(x[:, 0])  # 取 CLS token 的输出

# -----------------
# Multi-Scale CNN for Feature Extraction (TSConv)
# -----------------
class TSConv(nn.Sequential):
    """多尺度 CNN 结构"""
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
    """分类头"""
    def __init__(self, linear_in, nCls):
        super().__init__(
            nn.Flatten(), 
            nn.Linear(linear_in, nCls), 
            nn.LogSoftmax(dim=1)
        )

# -----------------
# MSVTNet with DiT and Hybrid Condition Fusion
# -----------------
class OursV2(nn.Module):
    def __init__(
        self,
        nCh: int,
        nTime: int,
        nCls: int,
        F: list[int] = [9, 9, 9, 9],
        C1: list[int] = [15, 31, 63, 125],
        C2: int = 15,
        D: int = 2,
        P1: int = 8,
        P2: int = 7,
        Pc: float = 0.3,
        nhead: int = 8,
        ff_ratio: int = 1,
        Pt: float = 0.5,
        layers: int = 4,
        cond_dim: int = 16,  # 每个分支的条件 embedding 维度
        b_preds: bool = True,
    ):
        super().__init__()
        self.nCh = nCh
        self.nTime = nTime
        self.b_preds = b_preds
        assert len(F) == len(C1), "The length of F and C1 should be equal."
        self.num_branches = len(F)
        
        # 各分支的多尺度 CNN，输出形状为 (B, t, d)
        self.mstsconv = nn.ModuleList([
            nn.Sequential(
                TSConv(nCh, F[i], C1[i], C2, D, P1, P2, Pc),
                # Rearrange：从 (B, d, 1, t) -> (B, t, d)
                Rearrange("B d 1 t -> B t d"),
            )
            for i in range(self.num_branches)
        ])
        
        # 每个分支独立的条件 embedding (用于按特征维度拼接)
        self.cond_embedding = nn.Parameter(torch.randn(self.num_branches, cond_dim))
        
        # 融合网络：将全局条件（均值）和各分支条件拼接后融合
        # 全局条件均值维度： cond_dim；各分支拼接条件维度： cond_dim * num_branches
        # 融合后输出维度设置为 cond_dim * num_branches，与 transformer 对应
        self.cond_fuse = nn.Sequential(
            nn.Linear(cond_dim * (self.num_branches + 1), cond_dim * self.num_branches),
            nn.ReLU(),
            nn.Linear(cond_dim * self.num_branches, cond_dim * self.num_branches)
        )
        
        # 利用一次前向推理确定 transformer 输入的尺寸
        with torch.no_grad():
            dummy = torch.randn(1, 1, nCh, nTime)
            tokens = [tsconv(dummy) for tsconv in self.mstsconv]  # 每个 token: (1, t, d)
            # 按特征维度拼接： (1, t, d*num_branches)
            x_dummy = torch.cat(tokens, dim=2)
            self.branch_token_num = tokens[0].shape[1]  # t
            d_model = tokens[0].shape[2] * self.num_branches
        
        # Transformer 的 cond_dim 需要与特征拼接方式一致，这里设置为 cond_dim * num_branches
        self.transformer = DiTTransformer(
            seq_len=self.branch_token_num, 
            d_model=d_model, 
            num_heads=nhead, 
            ff_ratio=ff_ratio, 
            cond_dim=cond_dim * self.num_branches, 
            num_layers=layers, 
            dropout=Pt
        )
        
        # 分类头输入尺寸为 d_model
        self.last_head = ClsHead(d_model, nCls)
        self.dropout = nn.Dropout(Pt)

    def forward(self, x):
        """
        x: (B, 1, nCh, nTime)
        """
        B = x.shape[0]
        # 分支特征提取：得到 list，每个元素形状 (B, t, d)
        branch_tokens = [tsconv(x) for tsconv in self.mstsconv]

        x_tokens = torch.cat(branch_tokens, dim=2)
        
        global_cond = self.cond_embedding.mean(dim=0, keepdim=True)  # (1, cond_dim)
        global_cond = global_cond.unsqueeze(1).expand(B, self.branch_token_num, -1)  # (B, t, cond_dim)
        
        branch_cond_list = [
            self.cond_embedding[i].unsqueeze(0).unsqueeze(1).expand(B, self.branch_token_num, -1)
            for i in range(self.num_branches)
        ]
        branch_cond = torch.cat(branch_cond_list, dim=2)  # (B, t, cond_dim*num_branches)
        
        # 融合全局条件和分支条件：拼接后输入融合网络
        # 拼接维度： (B, t, cond_dim*num_branches + cond_dim)
        cond_cat = torch.cat([branch_cond, global_cond], dim=2)
        fused_cond = self.cond_fuse(cond_cat)  # (B, t, cond_dim*num_branches)
        
        # 将 token 与对应条件传入 transformer
        out = self.transformer(x_tokens, fused_cond)
        out = self.last_head(out)
        return out

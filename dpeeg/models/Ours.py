import torch
import torch.nn as nn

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
        x += self.pe
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        seq_len,
        d_model,
        nhead,
        ff_ratio,
        Pt=0.5,
        num_layers=4,
    ) -> None:
        super().__init__()
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = PositionalEncoding(seq_len + 1, d_model)

        dim_ff = d_model * ff_ratio
        self.dropout = nn.Dropout(Pt)
        self.trans = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, nhead, dim_ff, Pt, batch_first=True, norm_first=True
            ),
            num_layers,
            norm=nn.LayerNorm(d_model),
        )

    def forward(self, x):
        b = x.shape[0]
        # print(x.shape)
        # print(self.cls_embedding.expand(b, -1, -1).shape)
        x = torch.cat((self.cls_embedding.expand(b, -1, -1), x), dim=1)
        x = self.pos_embedding(x)
        x = self.dropout(x)
        return self.trans(x)[:, 0]

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange


# -----------------
# Adaptive Layer Normalization (AdaLayerNorm)
# -----------------
class AdaLayerNorm(nn.Module):
    """DiT 中的 Adaptive Layer Normalization"""
    def __init__(self, d_model, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(cond_dim, d_model * 2)  # 生成 scale & shift

    def forward(self, x, cond):
        """x: (batch_size, seq_len, d_model), cond: (batch_size, cond_dim)"""
        scale, shift = self.fc(cond).chunk(2, dim=-1)  # 计算 Adaptive 参数
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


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
        x = x + self.attn(self.adaln1(x, cond), self.adaln1(x, cond), self.adaln1(x, cond))[0]
        x = x + self.ffn(self.adaln2(x, cond))
        return x


# -----------------
# DiT Transformer
# -----------------
class DiTTransformer(nn.Module):
    """带 AdaLayerNorm 的 Transformer"""
    def __init__(self, seq_len, d_model, num_heads, ff_ratio, cond_dim, num_layers=4, dropout=0.5):
        super().__init__()
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len + 1, d_model))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, ff_ratio, cond_dim, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, cond):
        b = x.shape[0]
        x = torch.cat((self.cls_embedding.expand(b, -1, -1), x), dim=1)
        x = x + self.pos_embedding
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x, cond)

        return self.norm(x[:, 0])  # 仅取 class token 输出


# -----------------
# Multi-Scale CNN for Feature Extraction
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


class ClsHead(nn.Sequential):
    """分类头"""
    def __init__(self, linear_in, nCls):
        super().__init__(nn.Flatten(), nn.Linear(linear_in, nCls), nn.LogSoftmax(dim=1))


# -----------------
# MSVTNet with DiT and AdaLayerNorm
# -----------------

class Ours(nn.Module):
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
        cond_dim: int = 16,  # 分支 embedding 维度
        b_preds: bool = True,
    ):
        super().__init__()
        self.nCh = nCh
        self.nTime = nTime
        self.b_preds = b_preds
        assert len(F) == len(C1), "The length of F and C1 should be equal."

        # CNN 提取不同尺度的局部特征
        self.mstsconv = nn.ModuleList([
            nn.Sequential(
                TSConv(nCh, F[b], C1[b], C2, D, P1, P2, Pc),
                Rearrange("b d 1 t -> b t d"),
            )
            for b in range(len(F))
        ])

        # 生成不同分支的条件 embedding
        self.cond_embedding = nn.Parameter(torch.randn(len(F), cond_dim))

        # 计算 Transformer 输入尺寸
        seq_len, d_model = self._forward_mstsconv().shape[1:3]

        # 采用 DiT Transformer
        self.transformer = DiTTransformer(seq_len, d_model, nhead, ff_ratio, cond_dim, layers, Pt)

        # 计算分类头输入尺寸
        linear_in = self._forward_flatten().shape[1]
        self.last_head = ClsHead(linear_in, nCls)

    def _forward_mstsconv(self, cat=True):
        x = torch.randn(1, 1, self.nCh, self.nTime)
        x = [tsconv(x) for tsconv in self.mstsconv]
        if cat:
            x = torch.cat(x, dim=2)
        return x

    def _forward_flatten(self):
        x = self._forward_mstsconv(cat=True)
        cond = self.cond_embedding.mean(dim=0, keepdim=True).expand(x.shape[0], -1)  # 计算 batch 级条件嵌入
        x = self.transformer(x, cond)
        return x.flatten(start_dim=1, end_dim=-1)

    def forward(self, x):
        """前向传播"""
        x = [tsconv(x) for tsconv in self.mstsconv]
        x = torch.cat(x, dim=2)
        cond = self.cond_embedding.mean(dim=0, keepdim=True).expand(x.shape[0], -1)  # 计算 batch 级条件嵌入
        x = self.transformer(x, cond)
        x = self.last_head(x)
        return x

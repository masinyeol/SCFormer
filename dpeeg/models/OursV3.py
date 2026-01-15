import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from .utils import Conv2dWithNorm, LinearWithNorm
from ..tools.docs import fill_doc

__all__ = ["Ours"]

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
        # 三次传入相同条件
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
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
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
        # 添加 CLS token
        x = torch.cat((self.cls_embedding.expand(B, -1, -1), x), dim=1)
        cls_cond = torch.zeros(B, 1, cond.shape[-1], device=cond.device, dtype=cond.dtype)
        cond = torch.cat((cls_cond, cond), dim=1)
        x = x + self.pos_embedding
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, cond)
        return self.norm(x[:, 0])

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
# 改进的图注意力网络 (GAT) 模块
# -----------------
class ScaleGAT(nn.Module):
    """
    利用图注意力机制建模不同尺度分支之间的关系。
    采用多头注意力来动态计算节点之间的权重，适合节点数较少的情况（例如 4 个尺度）。
    
    输入 x: (B, num_branches, in_dim)
    输出: (B, num_branches, out_dim)
    """
    def __init__(self, in_dim, out_dim, num_branches, num_heads=4, dropout=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.num_branches = num_branches
        
        # 线性变换，映射到多头空间
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        # 注意力参数：将连接后的特征映射到一个标量注意力分数上
        self.a = nn.Parameter(torch.Tensor(1, num_heads, 2 * out_dim))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, x):
        """
        x: (B, num_branches, in_dim)
        返回: (B, num_branches, out_dim)
        """
        B = x.shape[0]
        # 线性映射
        h = self.W(x)  # (B, num_branches, num_heads * out_dim)
        h = h.view(B, self.num_branches, self.num_heads, self.out_dim)  # (B, num_branches, num_heads, out_dim)
        h = h.transpose(1, 2)  # (B, num_heads, num_branches, out_dim)
        
        # 计算注意力系数
        # h_i 与 h_j：分别代表节点 i 和节点 j 的特征
        h_i = h.unsqueeze(3)  # (B, num_heads, num_branches, 1, out_dim)
        h_j = h.unsqueeze(2)  # (B, num_heads, 1, num_branches, out_dim)
        # 拼接两个节点特征： (B, num_heads, num_branches, num_branches, 2*out_dim)
        cat = torch.cat([h_i.expand(-1, -1, -1, self.num_branches, -1),
                         h_j.expand(-1, -1, self.num_branches, -1, -1)], dim=-1)
        # 计算注意力分数
        e = self.leaky_relu((cat * self.a).sum(dim=-1))  # (B, num_heads, num_branches, num_branches)
        # 归一化注意力系数
        attn = F.softmax(e, dim=-1)
        attn = self.dropout(attn)
        
        # 聚合消息
        out = torch.matmul(attn, h)  # (B, num_heads, num_branches, out_dim)
        # 将多头输出进行平均融合
        out = out.mean(dim=1)  # (B, num_branches, out_dim)
        return out

# -----------------
# MSVTNet with DiT, Hybrid Condition Fusion and Improved Scale GAT
# -----------------
class OursV3(nn.Module):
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
        
        # 多尺度 CNN 各分支：输出形状为 (B, t, d)
        self.mstsconv = nn.ModuleList([
            nn.Sequential(
                TSConv(nCh, F[i], C1[i], C2, D, P1, P2, Pc),
                Rearrange("B d 1 t -> B t d"),
            )
            for i in range(self.num_branches)
        ])
        
        # 每个分支独立的条件 embedding（用于直接生成条件信息）
        self.cond_embedding = nn.Parameter(torch.randn(self.num_branches, cond_dim))
        
        # 融合网络：结合全局均值、各分支条件拼接，以及改进的 GAT 得到的尺度关系
        # 全局条件均值： (1, cond_dim)，各分支拼接条件： (cond_dim*num_branches)
        # 改进的 GAT 输出维度设为 cond_dim*num_branches
        self.cond_fuse = nn.Sequential(
            nn.Linear(cond_dim * (self.num_branches + 1) + cond_dim * self.num_branches, cond_dim * self.num_branches),
            nn.ReLU(),
            nn.Linear(cond_dim * self.num_branches, cond_dim * self.num_branches)
        )
        
        # 改进的 Scale GNN，采用 GAT 机制来建模不同尺度之间的关系
        self.scale_gnn = ScaleGAT(in_dim=cond_dim, out_dim=cond_dim, num_branches=self.num_branches, num_heads=4, dropout=Pt)
        
        # 通过一次前向推理确定 Transformer 的输入尺寸
        with torch.no_grad():
            dummy = torch.randn(1, 1, nCh, nTime)
            tokens = [tsconv(dummy) for tsconv in self.mstsconv]  # 每个 token: (1, t, d)
            # 按特征维度拼接： (1, t, d*num_branches)
            x_dummy = torch.cat(tokens, dim=2)
            self.branch_token_num = tokens[0].shape[1]  # t
            d_model = tokens[0].shape[2] * self.num_branches
        
        # Transformer 的 cond_dim 为 cond_dim*num_branches，与特征拼接一致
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
        # 分支特征提取：每个分支输出 (B, t, d)
        branch_tokens = [tsconv(x) for tsconv in self.mstsconv]
        # 按特征维度拼接： (B, t, d*num_branches)
        x_tokens = torch.cat(branch_tokens, dim=2)
        
        # 方式1：直接使用各分支的条件均值（效果较好）
        global_cond = self.cond_embedding.mean(dim=0, keepdim=True)  # (1, cond_dim)
        global_cond = global_cond.unsqueeze(1).expand(B, self.branch_token_num, -1)  # (B, t, cond_dim)
        
        # 方式2：各分支条件直接拼接，每个分支扩展至 (B, t, cond_dim)
        branch_cond_list = [
            self.cond_embedding[i].unsqueeze(0).unsqueeze(1).expand(B, self.branch_token_num, -1)
            for i in range(self.num_branches)
        ]
        branch_cond = torch.cat(branch_cond_list, dim=2)  # (B, t, cond_dim*num_branches)
        
        # 方式3：利用各分支 token 做全局池化，得到尺度节点表示，用于 GAT 建模尺度间关系
        pooled_feats = [torch.mean(token, dim=1, keepdim=True) for token in branch_tokens]  # list of (B, 1, d)
        # 拼接成 (B, num_branches, d)
        pooled_feats = torch.cat(pooled_feats, dim=1)
        # 这里直接用 cond_embedding 作为节点初始特征（也可以对 pooled_feats 做投影），然后利用 GAT 更新
        node_feats = self.cond_embedding.unsqueeze(0).expand(B, -1, -1)  # (B, num_branches, cond_dim)
        gnn_out = self.scale_gnn(node_feats)  # (B, num_branches, cond_dim)
        # 将 GAT 输出按分支复制到每个 token： (B, t, cond_dim*num_branches)
        gnn_cond_list = [
            gnn_out[:, i, :].unsqueeze(1).expand(B, self.branch_token_num, -1)
            for i in range(self.num_branches)
        ]
        gnn_cond = torch.cat(gnn_cond_list, dim=2)
        
        # 融合全局条件、各分支条件和 GAT 输出
        cond_cat = torch.cat([branch_cond, global_cond, gnn_cond], dim=2)
        fused_cond = self.cond_fuse(cond_cat)
        
        # 将 token 与融合后的条件传入 Transformer
        out = self.transformer(x_tokens, fused_cond)
        out = self.last_head(out)
        return out

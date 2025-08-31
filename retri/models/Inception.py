import torch
from torch import nn
from torch.nn import functional as F
import torchvision

class CrossAttention(nn.Module):
    def __init__(self, in_dim1, in_dim2, k_dim, v_dim, num_heads):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.k_dim = k_dim
        self.v_dim = v_dim

        self.proj_q1 = nn.Linear(in_dim1, k_dim * num_heads, bias=False)
        self.proj_k2 = nn.Linear(in_dim2, k_dim * num_heads, bias=False)
        self.proj_v2 = nn.Linear(in_dim2, v_dim * num_heads, bias=False)
        self.proj_o = nn.Linear(v_dim * num_heads, in_dim1)

    def forward(self, x1, x2, mask=None):
        batch_size, seq_len1, in_dim1 = x1.size()
        seq_len2 = x2.size(1)

        q1 = x1.view(batch_size, seq_len1, self.num_heads, self.k_dim).permute(0, 2, 1, 3)
        k2 = x2.view(batch_size, seq_len2, self.num_heads, self.k_dim).permute(0, 2, 3, 1)
        v2 = x2.view(batch_size, seq_len2, self.num_heads, self.v_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q1, k2) / self.k_dim ** 0.5

        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)

        attn = F.softmax(attn, dim=-1)
        output = torch.matmul(attn, v2).permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len1, -1)
        output = self.proj_o(output)

        return output

class Inception(nn.Module):
    def __init__(self, num_classes=100, norm_layer=nn.LayerNorm, loss={'softmax,metric'}, **kwargs):
        super(Inception, self).__init__()
        self.loss = loss
        inception1 = torchvision.models.inception_v3(pretrained=True, aux_logits=True)
        inception2 = torchvision.models.inception_v3(pretrained=True, aux_logits=True)
        inception1.fc = nn.Identity()
        inception2.fc = nn.Identity()
        self.base = inception1
        self.base2 = inception2
        # 根据Inception_v3的输出特征图大小调整分类器的输入维度
        self.classifier = nn.Linear(2048, num_classes)
        self.cross = CrossAttention(in_dim1=1, in_dim2=1, k_dim=1, v_dim=1, num_heads=1)
    def forward(self, x, guang_x):
        if self.training:
            x, aux = self.base(x)
            guang_x, aux = self.base2(guang_x)
        else:
            x = self.base(x)
            guang_x = self.base2(guang_x)
        x = x.unsqueeze(-1)
        guang_x = guang_x.unsqueeze(-1)

        x = self.cross(x, guang_x) + x
        f = x.contiguous().view(x.size(0), -1)

        if not self.training:
            return f
        y = self.classifier(f)

        return y, f

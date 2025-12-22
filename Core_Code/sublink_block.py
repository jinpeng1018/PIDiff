class InLineAttention(nn.Module):
    def __init__(self, 
                 dim=384, 
                 num_heads=4, 
                 attn_drop=0., 
                 proj_drop=0., 
                 block_size=0,
                 qkv_bias=True, 
                 kernel_func='identity', 
                 **kwargs):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        num_heads = self.num_heads
        head_dim = self.head_dim
        
        qkv = self.qkv(x).view(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # [B, num_heads, N, head_dim]
        
        scaled_factor = (self.scale / N) ** 0.5
        
        k_t = k.transpose(-2, -1) * scaled_factor  # [B, num_heads, head_dim, N]
        v_scaled = v * scaled_factor  # [B, num_heads, N, head_dim]
        
        kv = torch.matmul(k_t, v_scaled)
        
        k_mean = k.mean(dim=2, keepdim=True)
        v_mean = v.mean(dim=2, keepdim=True)
        
        attn_term = torch.matmul(q, k_mean.transpose(-2, -1)) * self.scale
        x = torch.matmul(q, kv) + (1 - attn_term) * v_mean
        
        x = x.transpose(1, 2).contiguous().view(B, N, C)
        x = self.proj(x)
        return self.proj_drop(x)

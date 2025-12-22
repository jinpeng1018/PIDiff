class Crosslink(nn.Module):
    def __init__(self, 
                 n_embd, 
                 cross_embed, 
                 n_heads, 
                 attn_pdrop, 
                 resid_pdrop, 
                 block_size,
                 kernel_func='identity'):
        super().__init__()
        assert n_embd % n_heads == 0
        self.dim = n_embd
        self.num_heads = n_heads
        self.head_dim = n_embd // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.cross_key = nn.Linear(cross_embed, n_embd)
        self.cross_query = nn.Linear(n_embd, n_embd)
        self.cross_value = nn.Linear(cross_embed, n_embd)
        
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        self.proj = nn.Linear(n_embd, n_embd)
        
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))
        self.phi = None

    def _compute_attention(self, q, k, v, seq_len):
        scaled_factor = (self.scale / seq_len) ** 0.5
        
        k_t = k.transpose(-2, -1) * scaled_factor
        v_scaled = v * scaled_factor
        
        kv = torch.matmul(k_t, v_scaled)
        
        k_mean = k.mean(dim=2, keepdim=True)
        v_mean = v.mean(dim=2, keepdim=True)
        
        attn_term = torch.matmul(q, k_mean.transpose(-2, -1)) * self.scale
        return torch.matmul(q, kv) + (1 - attn_term) * v_mean

    def forward(self, x, cross_input=None):
        B, T, C = x.size()
        num_heads = self.num_heads
        head_dim = self.head_dim
        
        qkv = self.qkv(x).view(B, T, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, nh, T, hd]

        if self.phi is not None:
            q = self.phi(q)
            k = self.phi(k)

        y = self._compute_attention(q, k, v, T)
        y = y.transpose(1, 2).reshape(B, T, C)

        if cross_input is not None:
            T_C = cross_input.size(1)
            
            k_cross = self.cross_key(cross_input).view(B, T_C, num_heads, head_dim).permute(0, 2, 1, 3)
            v_cross = self.cross_value(cross_input).view(B, T_C, num_heads, head_dim).permute(0, 2, 1, 3)
            q_cross = self.cross_query(x).view(B, T, num_heads, head_dim).permute(0, 2, 1, 3)
            
            y_cross = self._compute_attention(q_cross, k_cross, v_cross, T_C)
            y += y_cross.transpose(1, 2).reshape(B, T, C)

        return self.resid_drop(self.proj(y))

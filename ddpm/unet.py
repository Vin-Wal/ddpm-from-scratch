import torch
import torch.nn as nn

def sinusoidal_embedding(t, dim):

    if dim <= 0 or dim % 2 != 0:
        raise ValueError("Embedding dimension must be positive and even.")


    half_d = dim//2
    i = torch.arange(0, half_d, dtype=torch.float32, device = t.device)
    freq = 10000 ** (-i/half_d)
    t = t.unsqueeze(1)
    freq = freq.unsqueeze(0)
    angle = t * freq 
    sin_angle = torch.sin(angle)
    cos_angle = torch.cos(angle)
    emb_t = torch.cat((sin_angle, cos_angle), dim = 1)

    return emb_t

class ResBlock(nn.Module):

    def __init__(self, in_ch, out_ch, time_dim):

        # call Super class's constructor
        super().__init__()

        # Layer Initilization 1
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        )

        # timestamp embedding
        self.time_proj = nn.Linear(time_dim, out_ch)

        # Layer Initilization 2
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        )

        # Define Skip Layer
        if in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1,padding=0)

    # layer Execution
    def forward(self, x, t_emb):
        h = self.block1(x)
        te = self.time_proj(t_emb)
        te = te[..., None, None]
        h = h + te
        h = self.block2(h)
        h = h + self.skip(x)

        return h



   
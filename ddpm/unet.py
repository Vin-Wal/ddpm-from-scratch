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

        # timestamp projection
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
class UNet(nn.Module):
    def __init__(self, base_ch=64, time_dim=256):

        super().__init__()
        self.base_ch = base_ch

        # time projection
        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # Input Conv
        self.input_conv = nn.Conv2d(1, base_ch, kernel_size=3, padding=1)

        # Encoder
        self.down1= ResBlock(base_ch, base_ch, time_dim)
        self.downsample1 = nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, stride=2)
        self.down2 = ResBlock(base_ch, 2*base_ch, time_dim)
        self.downsample2 = nn.Conv2d(2*base_ch, 2*base_ch, kernel_size=3, padding=1, stride=2)

        # Bottleneck
        self.middle = ResBlock(2*base_ch, 2*base_ch, time_dim)

        # Decoder
        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(2*base_ch, 2*base_ch, kernel_size=3, padding=1)
        )
        self.up2 = ResBlock(4*base_ch, base_ch, time_dim)
        self.upsample1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1)
        )
        self.up1 = ResBlock(2*base_ch, base_ch, time_dim)
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, 1, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        # Time conditioning
        t_emb = sinusoidal_embedding(t, self.base_ch)
        t_emb = self.time_mlp(t_emb)

        # Input convolution
        h = self.input_conv(x)

        # Encoder
        s1 = self.down1(h, t_emb)
        h = self.downsample1(s1)
        s2 = self.down2(h, t_emb)
        h = self.downsample2(s2)

        # Bottleneck
        h = self.middle(h, t_emb) 

        # Decoder
        h = self.upsample2(h)
        h = torch.concat((h, s2), dim=1)
        h = self.up2(h, t_emb)

        h = self.upsample1(h)
        h = torch.concat((h, s1), dim=1)
        h = self.up1(h, t_emb)

        # output
        h = self.out(h)
        return h











   
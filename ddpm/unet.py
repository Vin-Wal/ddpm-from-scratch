import torch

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

   
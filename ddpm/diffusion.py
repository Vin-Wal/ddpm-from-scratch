import torch
import torch.nn.functional as F
from ddpm.schedule import alphas_bar_from_betas

def q_sample(x0, t, noise, alphas_bar):

    alphas_bar_t = alphas_bar[t]

    alphas_bar_t = alphas_bar_t.reshape(-1, 1, 1, 1)


    signal_coeff = torch.sqrt(alphas_bar_t)
    signal_left = torch.mul(signal_coeff, x0)

    noise_coeff = torch.sqrt(1 - alphas_bar_t)
    noise_left = torch.mul(noise_coeff, noise)

    return (signal_left) + (noise_left)

def diffusion_loss(model, x0, alphas_bar):
    B = x0.shape[0]
    T = alphas_bar.shape[0]

    t = torch.randint(0, T, (B,), device = x0.device)
    noise = torch.randn_like(x0)

    xt = q_sample(x0, t, noise, alphas_bar)

    pred_noise = model(xt, t)

    loss = F.mse_loss(noise, pred_noise)

    return loss

@torch.no_grad()
def sample(model, shape, betas):
    device = next(model.parameters()).device
    betas = betas.to(device)
    T = len(betas)
    alphas = 1 - betas
    alphas_bar = alphas_bar_from_betas(betas)
    x = torch.randn(shape, device=device)
    batch_size = shape[0]

    for i in range(T - 1, -1, -1):
        t = torch.full((batch_size,), fill_value=i, dtype=torch.long, device=device)
        pred_noise = model(x, t)
        beta_t = betas[i]
        alpha_t = alphas[i]
        alphas_bar_t = alphas_bar[i]
        signal_scale = 1 / torch.sqrt(alpha_t)
        noise_scale = beta_t / torch.sqrt(1 - alphas_bar_t)

        mean_t = signal_scale * (x - noise_scale * pred_noise)

        if i > 0:
            alpha_bar_prev = alphas_bar[i - 1]
            posterior_variance = (
                beta_t * (1 - alpha_bar_prev) / (1 - alphas_bar_t) 
            )
            z = torch.randn_like(x)
            x = mean_t +  torch.sqrt(posterior_variance) * z 

        else:
            x = mean_t

    return x

        

         





 
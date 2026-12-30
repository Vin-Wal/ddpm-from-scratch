import torch
import torch.nn.functional as F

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

 
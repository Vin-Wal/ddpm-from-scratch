
"""Verify DDPM training by overfitting 16 fixed MNIST images."""

import torch
from torchvision import datasets
from torchvision.transforms import Compose, Normalize, ToTensor
from config import DATA_DIR
from ddpm.schedule import linear_beta_schedule, alphas_bar_from_betas
from ddpm.unet import UNet
from ddpm.diffusion import diffusion_loss

def main():
    transform = Compose([
        ToTensor(),
        Normalize(mean=(.5,), std=(.5,))
    ])

    train_dataset = datasets.MNIST(
        DATA_DIR, 
        train=True, 
        download=True,
        transform=transform
    )

    x0 = torch.stack([train_dataset[i][0] for i in range(16)])

    betas = linear_beta_schedule(1000)
    alphas_bar = alphas_bar_from_betas(betas)
    model = UNet()
    lr = 2e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    num_steps = 1000

    for i in range(num_steps):

        optimizer.zero_grad()
        loss = diffusion_loss(model, x0, alphas_bar)
        loss.backward()
        optimizer.step()

        if (i+1)%100 == 0:
            print(f"Step {i + 1}, Loss {loss.item():.6f}")

if __name__  == "__main__":
    main()















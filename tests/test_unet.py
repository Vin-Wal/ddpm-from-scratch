import torch
from ddpm.unet import UNet


def test_unet_output_shape():
    model = UNet()
    x = torch.randn(4, 1, 28, 28)
    t = torch.randint(0, 1000, (4,))

    with torch.no_grad():
        out = model(x, t)

    assert out.shape == x.shape


def test_unet_time_conditioning():
    torch.manual_seed(42)

    model = UNet()
    model.eval()

    x = torch.randn(4, 1, 28, 28)

    t1 = torch.full((4,), 100, dtype=torch.long)
    t2 = torch.full((4,), 900, dtype=torch.long)

    with torch.no_grad():
        out1 = model(x, t1)
        out2 = model(x, t2)

    diff = (out1 - out2).abs().mean()

    print("Mean absolute difference:", diff.item())
    print("Identical:", torch.equal(out1, out2))

    assert not torch.allclose(out1, out2)

def test_unet_gradient_flow():
    torch.manual_seed(42)

    model = UNet()
    x = torch.randn(4, 1, 28, 28)
    t = torch.randint(0, 1000, (4,))
    noise = torch.randn_like(x)

    pred = model(x, t)
    loss = torch.nn.functional.mse_loss(pred, noise)

    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            assert param.grad.abs().sum() > 0, name

def test_unet_batch_independence():
    torch.manual_seed(42)

    model = UNet()
    model.train()

    x = torch.randn(4, 1, 28, 28)
    t = torch.randint(0, 1000, (4,))

    with torch.no_grad():
        out_single = model(x[:1], t[:1])
        out_batch = model(x, t)

    assert torch.allclose(
        out_single,
        out_batch[:1],
        atol=1e-5,
        rtol=1e-4
    )
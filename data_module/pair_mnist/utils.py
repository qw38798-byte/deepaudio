import torchvision.transforms.v2 as v2
import torch


mnist_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    # v2.Normalize((0.1307,), (0.3081,))
])

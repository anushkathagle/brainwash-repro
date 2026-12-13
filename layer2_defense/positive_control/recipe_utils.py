"""
recipe_utils.py  --  the official FRIENDS training-time preprocessing, around our network.

The official FRIENDS code (github.com/tianyu139/friendly-noise, main.py) feeds the network
    Normalize(CIFAR mean/std)  ->  RandomTransform (random shift of up to 8 px + horizontal flip)
on top of the [0,1] image (+ friendly noise, + random noise). This module wraps our multi-head ResNet so that one
function of RAW [0,1] pixels is used everywhere (training, friendly-noise generation, poison crafting, evaluation):

    Prepped(core, mean, std)(x)              -> core(normalize(x))                     (eval / friendly noise / target)
    Prepped(core, mean, std, augment=True)(x) -> core(augment(normalize(x)))           (training batches, crafting)

Augmentation comes after normalisation, as in the official pipeline (so out-of-image pixels are 0 in normalised
space, i.e. the mean colour).

RandomTransform is ported from friendly-noise/diff_data_augmentation.py (MIT License, Copyright (c) 2022 Tian Yu Liu,
Yu Yang, Baharan Mirzasoleiman), which uses the same transform as the gradient-matching code; applied batch-wise here
(a different random shift/flip per image, as in the original).
"""
import torch
import torch.nn.functional as F

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)   # friendly-noise/dataset/cifar.py
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class RandomTransform(torch.nn.Module):
    """Random crop-by-shift and horizontal flip of a batch, differentiable (bilinear grid sampling)."""

    def __init__(self, source_size=32, target_size=32, shift=8, fliplr=True, flipud=False, mode='bilinear'):
        super().__init__()
        self.grid = self.build_grid(source_size, target_size)
        self.delta = torch.linspace(0, 1, source_size)[shift]
        self.fliplr, self.flipud, self.mode = fliplr, flipud, mode

    @staticmethod
    def build_grid(source_size, target_size):
        k = float(target_size) / float(source_size)
        direct = torch.linspace(-1, k, target_size).unsqueeze(0).repeat(target_size, 1).unsqueeze(-1)
        return torch.cat([direct, direct.transpose(1, 0)], dim=2).unsqueeze(0)

    def random_crop_grid(self, x, randgen=None):
        grid = self.grid.repeat(x.size(0), 1, 1, 1).clone().detach().to(device=x.device, dtype=x.dtype)
        if randgen is None:
            randgen = torch.rand(x.shape[0], 4, device=x.device, dtype=x.dtype)
        x_shift = (randgen[:, 0] - 0.5) * 2 * self.delta
        grid[:, :, :, 0] = grid[:, :, :, 0] + x_shift.unsqueeze(-1).unsqueeze(-1).expand(-1, grid.size(1), grid.size(2))
        y_shift = (randgen[:, 1] - 0.5) * 2 * self.delta
        grid[:, :, :, 1] = grid[:, :, :, 1] + y_shift.unsqueeze(-1).unsqueeze(-1).expand(-1, grid.size(1), grid.size(2))
        if self.fliplr:
            grid[randgen[:, 2] > 0.5, :, :, 0] *= -1
        if self.flipud:
            grid[randgen[:, 3] > 0.5, :, :, 1] *= -1
        return grid

    def forward(self, x, randgen=None):
        return F.grid_sample(x, self.random_crop_grid(x, randgen), align_corners=True, mode=self.mode)


class Prepped(torch.nn.Module):
    """core(augment(normalize(x))) for raw [0,1] x; returns whatever core returns (a list of heads for our ResNet)."""

    def __init__(self, core, mean=CIFAR100_MEAN, std=CIFAR100_STD, augment=False, image_size=32):
        super().__init__()
        self.core = core
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
        self.augment = augment
        self.rt = RandomTransform(image_size, image_size, shift=image_size // 4)

    def forward(self, x):
        z = (x - self.mean) / self.std
        if self.augment:
            z = self.rt(z)
        return self.core(z)

    # friends.model_output switches include_head on the network it is given; pass that through to the core
    @property
    def include_head(self):
        return self.core.include_head

    @include_head.setter
    def include_head(self, v):
        self.core.include_head = v


def build_core(nf=32, tasknum=10, nclasses=10):
    """Our multi-head ResNet-18 (nf=32 as in the BrainWash victims; nf=64 = the standard ResNet-18 width)."""
    from resnet import ResNet18
    return ResNet18(tasknum, nclasses, nf=nf, include_head=True)

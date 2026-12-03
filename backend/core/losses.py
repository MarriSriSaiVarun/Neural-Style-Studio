import torch
import torch.nn as nn
import torch.nn.functional as F


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    b, c, h, w = features.size()
    F_mat = features.view(b, c, h * w)
    G = torch.bmm(F_mat, F_mat.transpose(1, 2))
    return G.div(c * h * w)


class ContentLoss(nn.Module):
    def __init__(self, target: torch.Tensor):
        super().__init__()
        self.target = target.detach()
        self.loss = torch.tensor(0.0)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.loss = F.mse_loss(input, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature: torch.Tensor):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss = torch.tensor(0.0)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        G = gram_matrix(input)
        self.loss = F.mse_loss(G, self.target)
        return input


class TotalVariationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.tensor(0.0)

    def compute(self, img: torch.Tensor) -> torch.Tensor:
        h_var = torch.sum(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
        w_var = torch.sum(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
        self.loss = h_var + w_var
        return self.loss

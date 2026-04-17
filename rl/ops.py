import torch
import torch.nn.functional as F


def compute_effective_rank(features: torch.Tensor) -> float:
    centered = features.detach().to(dtype=torch.float64)
    centered = centered - centered.mean(dim=0, keepdim=True)
    if centered.shape[0] < 2:
        return 1.0

    cov = (centered.T @ centered) / centered.shape[0]
    eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    total_variance = eigenvalues.sum()
    if total_variance <= 1e-12:
        return 1.0

    probs = eigenvalues / total_variance
    probs = probs.clamp_min(1e-10)
    entropy = -(probs * torch.log(probs)).sum()
    return float(torch.exp(entropy).item())


class TwoHot:
    def __init__(self, device: torch.device, lower: float = -10, upper: float = 10, num_bins: int = 101):
        self.bins = torch.linspace(lower, upper, num_bins, device=device)
        self.bins = self.bins.sign() * (self.bins.abs().exp() - 1)
        self.num_bins = num_bins

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        diff = x - self.bins.reshape(1, -1)
        diff = diff - 1e8 * (torch.sign(diff) - 1)
        ind = torch.argmin(diff, 1, keepdim=True)

        lower = self.bins[ind]
        upper = self.bins[(ind + 1).clamp(0, self.num_bins - 1)]
        weight = (x - lower) / (upper - lower).clamp_min(1e-8)

        two_hot = torch.zeros(x.shape[0], self.num_bins, device=x.device)
        two_hot.scatter_(1, ind, 1 - weight)
        two_hot.scatter_(1, (ind + 1).clamp(0, self.num_bins - 1), weight)
        return two_hot

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return (F.softmax(x, dim=-1) * self.bins).sum(-1, keepdim=True)

    def cross_entropy_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.log_softmax(pred, dim=-1)
        target = self.transform(target)
        return -(target * pred).sum(-1, keepdim=True)


def realign(x: torch.Tensor, discrete: bool) -> torch.Tensor:
    return F.one_hot(x.argmax(1), x.shape[1]).float() if discrete else x.clamp(-1, 1)


def masked_mse(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (F.mse_loss(x, y, reduction='none') * mask).mean()


def multi_step_reward(reward: torch.Tensor, not_done: torch.Tensor, discount: float):
    ms_reward = 0
    scale = 1
    for i in range(reward.shape[1]):
        ms_reward += scale * reward[:, i]
        scale *= discount * not_done[:, i]
    return ms_reward, scale


def maybe_augment_state(state: torch.Tensor, next_state: torch.Tensor, pixel_obs: bool, use_augs: bool):
    if pixel_obs and use_augs:
        if len(state.shape) != 5:
            state = state.unsqueeze(1)
        batch_size, horizon, history, height, width = state.shape

        both_state = torch.concatenate(
            [
                state.reshape(-1, history, height, width),
                next_state.reshape(-1, history, height, width),
            ],
            0,
        )
        both_state = shift_aug(both_state)

        state, next_state = torch.chunk(both_state, 2, 0)
        state = state.reshape(batch_size, horizon, history, height, width)
        next_state = next_state.reshape(batch_size, horizon, history, height, width)

        if horizon == 1:
            state = state.squeeze(1)
            next_state = next_state.squeeze(1)
    return state, next_state


def shift_aug(image: torch.Tensor, pad: int = 4) -> torch.Tensor:
    batch_size, _, height, width = image.size()
    image = F.pad(image, (pad, pad, pad, pad), 'replicate')
    eps = 1.0 / (height + 2 * pad)

    arange = torch.linspace(
        -1.0 + eps,
        1.0 - eps,
        height + 2 * pad,
        device=image.device,
        dtype=torch.float,
    )[:height]
    arange = arange.unsqueeze(0).repeat(height, 1).unsqueeze(2)

    base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
    base_grid = base_grid.unsqueeze(0).repeat(batch_size, 1, 1, 1)

    shift = torch.randint(
        0,
        2 * pad + 1,
        size=(batch_size, 1, 1, 2),
        device=image.device,
        dtype=torch.float,
    )
    shift *= 2.0 / (height + 2 * pad)
    return F.grid_sample(image, base_grid + shift, padding_mode='zeros', align_corners=False)

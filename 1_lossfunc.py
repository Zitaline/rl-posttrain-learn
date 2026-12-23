import torch


def importance_sampling_loss(
    target_logprobs: torch.Tensor,
    sampling_logporbs: torch.Tensor,
    advantages: torch.Tensor,
):
    prob_ratio = torch.exp(target_logprobs - sampling_logporbs)
    loss = -(prob_ratio * advantages).mean()
    return loss


def ppo_loss(
    target_logprobs: torch.Tensor,
    sampling_logporbs: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
):
    prob_ratio = torch.exp(target_logprobs - sampling_logporbs)
    loss = (
        -torch.minimum(prob_ratio, torch.clamp(prob_ratio, 1 - eps_low, 1 + eps_high))
        * advantages
    ).mean()
    return loss


def cispo_loss(
    target_logprobs: torch.Tensor,
    sampling_logporbs: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
):
    prob_ratio = torch.exp(target_logprobs - sampling_logporbs)
    clipped_prob_ration = torch.clamp(prob_ratio, 1 - eps_low, 1 + eps_high)
    clipped_prob_ration = clipped_prob_ration.detach()  # Stop Gradient
    loss = -(clipped_prob_ration * target_logprobs * advantages).mean()
    return loss

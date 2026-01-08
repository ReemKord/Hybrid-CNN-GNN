# ranger_optimizer.py

import math
from typing import Iterable, Optional

import torch
from torch.optim import Optimizer


class RAdam(Optimizer):
    """
    Rectified Adam (RAdam) optimizer.

    This is a PyTorch implementation of RAdam as described in:
    "On the Variance of the Adaptive Learning Rate and Beyond".
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

        self.buffer = [[None, None, None] for _ in range(10)]

    def step(self, closure: Optional[callable] = None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError("RAdam does not support sparse gradients")

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p.data)
                    state["exp_avg_sq"] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1
                step = state["step"]

                # Weight decay
                if group["weight_decay"] != 0:
                    p.data.add_(-group["weight_decay"] * group["lr"], p.data)

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                buffered = self.buffer[step % 10]
                if buffered[0] == step:
                    N_sma, step_size = buffered[1], buffered[2]
                else:
                    beta2_t = beta2 ** step
                    N_sma_max = 2 / (1 - beta2) - 1
                    N_sma = N_sma_max - 2 * step * beta2_t / (1 - beta2_t)
                    buffered[0] = step
                    buffered[1] = N_sma

                    if N_sma > 5:
                        step_size = (
                            group["lr"]
                            * math.sqrt(
                                (1 - beta2_t)
                                * (N_sma - 4)
                                / (N_sma_max - 4)
                                * (N_sma - 2)
                                / N_sma
                                * N_sma_max
                                / (N_sma_max - 2)
                            )
                            / (1 - beta1 ** step)
                        )
                    else:
                        step_size = group["lr"] / (1 - beta1 ** step)
                    buffered[2] = step_size

                # Update
                if buffered[1] > 5:
                    denom = exp_avg_sq.sqrt().add_(group["eps"])
                    p.data.addcdiv_(exp_avg, denom, value=-step_size)
                else:
                    p.data.add_(exp_avg, alpha=-step_size)

        return loss


class Lookahead(Optimizer):
    """
    Lookahead optimizer wrapper.

    Wraps another optimizer (e.g., RAdam) and performs slow-weight updates.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        alpha: float = 0.5,
        k: int = 6,
    ):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("Invalid alpha value")
        if not 1 <= k:
            raise ValueError("Invalid k value")

        self.optimizer = optimizer
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state

        self.alpha = alpha
        self.k = k
        self._step = 0

        # Backup for slow weights
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                state["slow_param"] = p.data.clone().detach()

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, closure: Optional[callable] = None):
        loss = self.optimizer.step(closure)
        self._step += 1

        if self._step % self.k == 0:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    slow = state["slow_param"]
                    # slow + alpha * (fast - slow)
                    slow.add_(p.data - slow, alpha=self.alpha)
                    p.data.copy_(slow)

        return loss


class Ranger(Optimizer):
    """
    Ranger optimizer = RAdam + Lookahead.

    Usage:
        base_optimizer = Ranger(model.parameters(), lr=1e-3, weight_decay=1e-4)
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        alpha: float = 0.5,
        k: int = 6,
    ):
        radam = RAdam(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        self.optimizer = Lookahead(radam, alpha=alpha, k=k)
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, closure: Optional[callable] = None):
        return self.optimizer.step(closure)

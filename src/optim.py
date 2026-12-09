from __future__ import annotations

from typing import Any, Dict, Iterable, Type

import torch
from torch.optim import Optimizer


class SAM(Optimizer):
    """
    Sharpness-Aware Minimization (Foret et al., 2021) wrapping a base optimizer (e.g., AdamW).

    Step 1 (Ascent): perturb parameters w -> w + e_w, where e_w = rho * g / (||g||_2 + 1e-12).
    Step 2 (Descent): restore original weights w, then apply base_optimizer.step() once
    using the gradient evaluated at w + e_w (preserving AdamW decoupled weight decay).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer_cls: Type[Optimizer],
        rho: float = 0.05,
        **kwargs: Any,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"Invalid rho value for SAM: {rho}. Must be >= 0.0.")
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def _grad_norm(self) -> torch.Tensor:
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            p.grad.detach().norm(p=2).to(shared_device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0, device=shared_device)
        return torch.norm(torch.stack(norms), p=2)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = True) -> float:
        """Ascent step: perturb weights to w + e_w and return unperturbed global grad norm."""
        grad_norm = self._grad_norm()
        grad_norm_val = float(grad_norm.item())

        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = p.grad.detach() * scale.to(p.device)
                p.add_(e_w)

        if zero_grad:
            self.zero_grad(set_to_none=True)
        return grad_norm_val

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        """Descent step: restore weights w, then apply base optimizer step."""
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.data.copy_(self.state[p].pop("old_p"))

        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def zero_grad(self, set_to_none: bool = False) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> Dict[str, Any]:
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups
from typing import Iterable

import torch
from torch import Tensor
from torch.optim import Optimizer, AdamW, Muon


class MuonWithAdamW(Optimizer):
    def __init__(
        self,
        muon_parameters: Iterable[Tensor],
        *,
        adamw_parameters: Iterable[Tensor],
        lr: float=1e-4,
        weight_decay: float = 0.01,
    ):
        muon_lr = lr * 10
        moun_weight_decay = weight_decay * 10

        self.muon = Muon(
            muon_parameters,
            lr=muon_lr,
            weight_decay=moun_weight_decay,
            adjust_lr_fn="match_rms_adamw"
        )

        self.adamw = AdamW(
            adamw_parameters,
            lr=lr,
            weight_decay=weight_decay
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none)
        self.adamw.zero_grad(set_to_none)

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def add_param_group(self, param_group):
        params = param_group['params']
        muon_sub = []
        adamw_sub = []
        for p in params:
            if p.ndim == 2 and 'weight' in param_group.get('name', ''):
                muon_sub.append(p)
            else:
                adamw_sub.append(p)

        if muon_sub and self.muon:
            muon_group = param_group.copy()
            muon_group['params'] = muon_sub
            self.muon.add_param_group(muon_group)
        if adamw_sub and self.adamw:
            adamw_group = param_group.copy()
            adamw_group['params'] = adamw_sub
            self.adamw.add_param_group(adamw_group)

    def state_dict(self):
        return {
            'muon': self.muon.state_dict() if self.muon else None,
            'adamw': self.adamw.state_dict() if self.adamw else None,
        }

    def load_state_dict(self, state_dict):
        self.muon.load_state_dict(state_dict['muon'])
        self.adamw.load_state_dict(state_dict['adamw'])

    @property
    def state(self):
        return self.muon.state | self.adamw.state

    @property
    def defaults(self):
        return self.adamw.defaults

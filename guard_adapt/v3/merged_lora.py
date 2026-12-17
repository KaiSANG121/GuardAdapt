"""Disposable, inference-only Arm C effective weights."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from guard_adapt.diag_lora import LoRALinear
from guard_adapt.v3.policy_arm_c import V3Policy


class MergedLoRA(LoRALinear):
    merge_enabled = True
    _merged_weight = None
    _merged_versions = None

    def forward(self, x):
        if not self.enabled:
            return self.base(x)
        if torch.is_grad_enabled() or not self.merge_enabled:
            return super().forward(x)
        versions = (self.a._version, self.b._version)
        if self._merged_weight is None or versions != self._merged_versions:
            delta = self.b.float() @ self.a.float()
            self._merged_weight = (self.base.weight.float() + delta * self.scale).to(self.base.weight.dtype)
            self._merged_versions = versions
        return F.linear(x, self._merged_weight, self.base.bias)


class MergedPolicy(V3Policy):
    def set_arm(self, arm, seed=0, **options):
        super().set_arm(arm, seed, **options)
        if arm == "C":
            for layer in self.adapters.values():
                assert type(layer) is LoRALinear
                layer.__class__ = MergedLoRA

    @contextmanager
    def merging(self, enabled):
        layers = [layer for layer in self.adapters.values() if isinstance(layer, MergedLoRA)]
        previous = [layer.merge_enabled for layer in layers]
        for layer in layers:
            layer.merge_enabled = enabled
            if not enabled:
                layer._merged_weight = layer._merged_versions = None
        try:
            yield
        finally:
            for layer, flag in zip(layers, previous, strict=True):
                layer.merge_enabled = flag

    def update(self, *args, **kwargs):
        with self.merging(False):
            return super().update(*args, **kwargs)

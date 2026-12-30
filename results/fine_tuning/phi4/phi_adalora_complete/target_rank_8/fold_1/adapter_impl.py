
import torch
from torch import nn

class AdaLoraBranch(nn.Module):
    """AdaLoRA delta only; no additional base projection."""

    def __init__(self, in_features, out_features, rank, alpha, dropout,
                 device=None):
        super().__init__()
        self.lora_A = nn.ParameterDict({
            "default": nn.Parameter(torch.empty(
                rank, in_features, device=device, dtype=torch.float32
            ))
        })
        self.lora_E = nn.ParameterDict({
            "default": nn.Parameter(torch.zeros(
                rank, 1, device=device, dtype=torch.float32
            ))
        })
        self.lora_B = nn.ParameterDict({
            "default": nn.Parameter(torch.empty(
                out_features, rank, device=device, dtype=torch.float32
            ))
        })
        self.ranknum = nn.ParameterDict({
            "default": nn.Parameter(
                torch.tensor([float(rank)], device=device),
                requires_grad=False,
            )
        })
        self.scaling = float(alpha) if alpha > 0 else float(rank)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.lora_A["default"], mean=0.0, std=0.02)
        nn.init.normal_(self.lora_B["default"], mean=0.0, std=0.02)

    def forward(self, x):
        A = self.lora_A["default"]
        B = self.lora_B["default"]
        E = self.lora_E["default"]
        x = self.dropout(x.to(A.dtype))
        return (
            (x @ (A * E).T @ B.T)
            * self.scaling
            / (self.ranknum["default"] + 1e-5)
        )


class PhiQVAdaLoRA(nn.Module):
    """Keep the original fused QKV projection; adapt Q and V only."""

    def __init__(self, base_layer, q_size, kv_size, rank, alpha, dropout):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.q_size = q_size
        self.kv_size = kv_size
        self._phi_qv_adalora = True

        assert self.out_features == q_size + 2 * kv_size
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)

        device = base_layer.weight.device
        self.q_adapter = AdaLoraBranch(
            self.in_features, q_size, rank, alpha, dropout, device
        )
        self.v_adapter = AdaLoraBranch(
            self.in_features, kv_size, rank, alpha, dropout, device
        )

    def forward(self, x):
        base = self.base_layer(x)
        q, k, v = torch.split(
            base, [self.q_size, self.kv_size, self.kv_size], dim=-1
        )
        return torch.cat([
            q + self.q_adapter(x).to(base.dtype),
            k,
            v + self.v_adapter(x).to(base.dtype),
        ], dim=-1)


def orthogonal_regularization(model):
    """Same mean Frobenius penalty over A/B matrices as PEFT."""
    penalties = []
    for name, parameter in model.named_parameters():
        if (
            "lora_A.default" in name
            or "lora_B.default" in name
        ):
            covariance = (
                parameter @ parameter.T
                if "lora_A.default" in name
                else parameter.T @ parameter
            )
            identity = torch.eye(
                covariance.shape[0],
                device=covariance.device,
                dtype=covariance.dtype,
            )
            penalties.append(torch.norm(covariance - identity, p="fro"))

    if not penalties:
        raise RuntimeError("No AdaLoRA A/B matrices found.")
    return torch.stack(penalties).mean()

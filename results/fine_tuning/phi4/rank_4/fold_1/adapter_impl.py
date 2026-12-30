import math
import torch
from torch import nn

class PhiQVLoRA(nn.Module):
    """Separate LoRA updates for Q and V; the fused K slice is unchanged."""

    _phi_qv_lora = True

    def __init__(self, base_layer, q_size, kv_size, rank, alpha, dropout):
        super().__init__()
        self.base_layer = base_layer
        self.q_size = q_size
        self.kv_size = kv_size
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        assert self.out_features == q_size + 2 * kv_size

        device = base_layer.weight.device

        # FP32 adapter parameters; autocast controls training computation.
        self.lora_A_q = nn.Parameter(
            torch.empty(rank, self.in_features, device=device)
        )
        self.lora_B_q = nn.Parameter(
            torch.zeros(q_size, rank, device=device)
        )
        self.lora_A_v = nn.Parameter(
            torch.empty(rank, self.in_features, device=device)
        )
        self.lora_B_v = nn.Parameter(
            torch.zeros(kv_size, rank, device=device)
        )

        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, x):
        base_output = self.base_layer(x)
        adapter_input = self.dropout(x.to(self.lora_A_q.dtype))

        delta_q = torch.nn.functional.linear(
            torch.nn.functional.linear(adapter_input, self.lora_A_q),
            self.lora_B_q,
        ) * self.scaling

        delta_v = torch.nn.functional.linear(
            torch.nn.functional.linear(adapter_input, self.lora_A_v),
            self.lora_B_v,
        ) * self.scaling

        q_end = self.q_size
        k_end = q_end + self.kv_size

        return torch.cat(
            [
                base_output[..., :q_end] + delta_q.to(base_output.dtype),
                base_output[..., q_end:k_end],
                base_output[..., k_end:] + delta_v.to(base_output.dtype),
            ],
            dim=-1,
        )

import torch
from torch import nn



# hidden_states 받아서 정규화 하는 class 
# 파라미터를 fp32로 통일하여 형변환 코드 생략 
# 입력 : hidden_states - [B, N, D]
# 출력 : hidden_states (정규화 된) - [B, N, D]
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states


# SiLU를 통해 비선형성을 부여하는 Feed Forward class
# SwiGLU의 Gate를 통해 비선형 표현력 부여 
# 입력 : hidden_states - [B, N ,D]
# 출력 : hidden_states - [B, N ,D]
class MLPLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return output
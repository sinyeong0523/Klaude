import torch
from torch import nn
import math



# hidden_states 받아서 정규화 하는 class 
# autocast bf16 지원 
# 입력 : hidden_states
# 출력 : hidden_states (정규화 된)
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


# SiLU를 통해 비선형성을 부여하는 Feed Forward class
# SwiGLU의 Gate를 통해 비선형 표현력 부여 
# 입력 : hidden_states 
# 출력 : hidden_states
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


# Q, K에 적용하기 위한 회전 계수 계산
# 2048 max_seq_len에 맞게 rope_theta 기본값 10000 설정
# dim은 head_dim 값
# 입력 : hidden_state, position_ids
# 출력 : position_embeddings - 회전 계수
class RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, rope_theta: int = 10000):
        super().__init__()

        # Compute the inverse frequencies
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos(), emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Q, K 벡터를 분리 후 뒤쪽 절반을 부호 반전 후 앞으로 이동
# 입출력 : QK 텐서
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Q, K, position_emb 값을 받아서 RoPE 위치 값을 Q, K에 반영
# 입력 : Q 텐서, K 텐서, cos 회전 계수, sin 회전 계수
# 출력 : Q 텐서, K 텐서 (위치 정보가 반영된)
def apply_rotary_pos_embedding(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim).to(query.dtype)
    sin = sin.unsqueeze(unsqueeze_dim).to(query.dtype)
    query_embed = (query * cos) + (rotate_half(query) * sin)
    key_embed = (key * cos) + (rotate_half(key) * sin)
    return query_embed, key_embed


# hidden_state, head 개수, eps 값을 받아 어텐션을 수행하는 class
# causal 마스킹 사용, 패딩 사용시 right 패딩만 가능
# KV 캐시 기능 구현
# 입력 : hidden_state, 포지션 임베딩, 어텐션 마스크, KV캐시, use_cache
# 출력 : hidden_state, KV캐시
class SelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int, rms_norm_eps: float):
        super().__init__()
        self.head_dim = hidden_size // num_attention_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_attention_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * self.head_dim, hidden_size, bias=False)

        self.q_layer_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_layer_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], attention_mask,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_layer_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_layer_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states, key_states = apply_rotary_pos_embedding(query_states, key_states, *position_embeddings)

        if past_key_value is not None:
            past_key, past_value = past_key_value

            key_states = torch.cat(
                [past_key, key_states], dim=2
            )

            value_states = torch.cat(
                [past_value, value_states], dim=2
            )

        present_key_value = (
            (key_states, value_states) if use_cache else None
        )

        attn_output = nn.functional.scaled_dot_product_attention(
            query_states, key_states, value_states, scale=self.scaling, attn_mask=attention_mask, is_causal=is_causal
        )
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, present_key_value


# 디코더 레이어 클래스 
# 정규화 > 어텐션  > residual > 정규화 > feedforward > residual
# KV 캐시 기능 구현
# 입력 : hidden_states, 포지션 임베딩, 어텐션 마스크, KV캐시, use_cache
# 출력 : hidden_states, KV캐시
class DecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_attention_heads: int, rms_norm_eps: float):
        super().__init__()
        self.hidden_size = hidden_size

        self.self_attn = SelfAttention(
            hidden_size=hidden_size, num_attention_heads=num_attention_heads, rms_norm_eps=rms_norm_eps
        )

        self.mlp = MLPLayer(hidden_size, intermediate_size)
        self.input_layer_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layer_norm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], attention_mask,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_causal: bool = False
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        
        residual = hidden_states
        hidden_states = self.input_layer_norm(hidden_states)

        # Self Attention
        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            is_causal=is_causal,
        )
        hidden_states = residual + hidden_states

        # Feed Forward + Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layer_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, present_key_value


# input_ids 받아서 최종적으로 logits을 출력하는 클래스
# 임베딩 > 포지션 임베딩 > 디코더 레이어(21 layer) > 정규화 > lm_head
# 체크포인팅 기능 제거 (96GB VRAM이면 SLM에서 충분)
# 파라미터 처음에 알아서 초기화 해줌
# 학습시 causal 사용, 패딩 사용시 right 패딩만 가능
# KV 캐시 사용 가능
# FP32 파라미터 사용 기준
#
### 사용법 (중요) :  ###
#------------------------------------------
# 첫번째 - 학습 사용법
#
# 1. 캐시 사용 안함
# 2. right 패딩 사용 가능
# 3. input_ids - (B, N), position_ids - (B, N) 
#  ex) input_ids = torch.tensor([
#       [10, 20, 30, 40, 50],
#       [11, 21, 31, 41, 51],
#      ])
#      position_ids = tensor([
#       [0, 1, 2, 3, 4],
#       [0, 1, 2, 3, 4],
#      ])
# 4. logits - (B, N, V)
# 5. 학습 때 패딩을 쓸 경우 정답 labels의 패딩 위치는 -100으로 두어 loss에서 제외 시킬 것
# 6. 모델 내부에서 shift하지 않으므로 loss 계산 시 logits[:, :-1]과 labels[:, 1:]을 맞출 것
#
# 입력 : input_ids, None, False, position_ids
# 출력 : logits, None
# ----------------------------------------
# 두번째 : 추론 사용법
#
# 1. KV캐시 사용 가능
# 2. 패딩 사용 불가
# 3. input_ids - (1, 1) *** prefill은 (1, N)
# 4. logits - (1, 1, vocab_size) *** prefill은 (1, N, vocab_size)
# 5. KV캐시는 그대로 받아서 다시 모델의 입력으로 넣으면 됨 (변환 X)
#
# 입력 : input_ids, KV캐시, True, None *** prefill은 (prompt_ids, use_cache=True)
# 출력 : logits, KV캐시
class KlaudeGPT(nn.Module):
    def __init__(
        self,
        pad_token_id: int,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_hidden_layers: int,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()

        self.pad_token_id = pad_token_id

        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.rotary_emb = RotaryEmbedding(hidden_size // num_attention_heads)

        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(hidden_size, intermediate_size, num_attention_heads, rms_norm_eps)
                for _ in range(num_hidden_layers)
            ]
        )

        self.layer_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * num_hidden_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=residual_std)

    @torch.no_grad()
    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        
    def forward(
        self,
        input_ids: torch.LongTensor,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, tuple | None]:

        batch_size, seq_len = input_ids.shape

        past_seq_len = 0
        if past_key_values is not None:
            past_seq_len = past_key_values[0][0].shape[2]

        if past_seq_len == 0:
            attention_mask = None
            is_causal = True
        elif seq_len == 1:
            attention_mask = None
            is_causal = False
        else:
            raise NotImplementedError("캐시가 있을 때는 seq_len=1만 지원")

        if position_ids is None:
            position_ids = torch.arange(
                past_seq_len,
                past_seq_len + seq_len,
                device=input_ids.device,
            ).unsqueeze(0).expand(batch_size, -1)
        
        inputs_embeds = self.embed_tokens(input_ids)
        
        position_embeddings = self.rotary_emb(
            inputs_embeds,
            position_ids,
        )

        hidden_states = inputs_embeds

        next_decoder_cache = [] if use_cache else None

        for idx, decoder_layer in enumerate(self.decoder_layers):

            past_key_value = (
                past_key_values[idx]
                if past_key_values is not None
                else None
            )

            hidden_states, present_key_value = decoder_layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
                is_causal=is_causal,
            )

            if use_cache:
                next_decoder_cache.append(present_key_value)

        hidden_states = self.layer_norm(hidden_states)
        logits = self.lm_head(hidden_states)

        return logits, (tuple(next_decoder_cache) if use_cache else None)

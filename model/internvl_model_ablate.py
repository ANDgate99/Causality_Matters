# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import warnings
from typing import Optional, Tuple, Callable

import torch
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers import GenerationConfig
from transformers.utils import logging
from transformers.processing_utils import Unpack

from model.InternVL3_5_8B_Instruct.modeling_internvl_chat import InternVLChatModel
from model.InternVL3_5_8B_Instruct.configuration_internvl_chat import InternVLChatConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from transformers.models.qwen3.modeling_qwen3 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
)
logger = logging.get_logger(__name__)


def wrap_model():
    Qwen3Attention.forward = forward_operate
    return

def forward_operate(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    past_key_value: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    cos = cos.clone()
    sin = sin.clone()
    if hasattr(self, "reverse_flag") and self.reverse_flag:
        video_idx = self.video_idx
        if video_idx.numel() > 1:
            diffs = video_idx[1:] - video_idx[:-1]
            boundaries = torch.nonzero(diffs != 1, as_tuple=False).flatten() + 1
            segments = torch.tensor_split(video_idx, boundaries.tolist()) if boundaries.numel() > 0 else [video_idx]
        else:
            segments = [video_idx]
        if len(segments) == 8:
            reversed_video_idx = torch.cat(segments[::-1], dim=0)
            cos[:, video_idx, :] = cos[:, reversed_video_idx, :]
            sin[:, video_idx, :] = sin[:, reversed_video_idx, :]
        else:
            logger.warning_once(f"Expected 8 segments in video_idx, found {len(segments)}; skipping reversal.")
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    attention_interface: Callable = eager_attention_forward
    if self.config._attn_implementation != "eager":
        if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
            logger.warning_once(
                "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
        else:
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,  # diff with Llama
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


class CustomInternVLChatModel(InternVLChatModel):

    def __init__(self, config: InternVLChatConfig, vision_model=None, language_model=None, use_flash_attn=True):
        super().__init__(config)

    def set_reverse_flag(self, reverse_flag):
        for layer in self.language_model.model.layers:
            layer.self_attn.reverse_flag = reverse_flag
        return

    def reset_flag(self):
        for layer in self.language_model.model.layers:
            layer.self_attn.position_flag = False
        return

    def set_flag(self, idx, window_size=1):
        window_start = max(0, idx - window_size // 2)
        window_end = min(len(self.language_model.model.layers), idx + window_size // 2 + 1)
        for i in range(window_start, window_end):
            self.language_model.model.layers[i].self_attn.position_flag = True
        return

    @torch.no_grad()
    def generate(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            input_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            visual_features: Optional[torch.FloatTensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            output_hidden_states: Optional[bool] = None,
            **generate_kwargs,
    ) -> torch.LongTensor:

        assert self.img_context_token_id is not None
        if pixel_values is not None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(pixel_values)
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            input_ids = input_ids.reshape(B * N)
            selected = (input_ids == self.img_context_token_id)

            # find index of video tokens and text tokens
            video_idx = torch.where(selected)[0]
            query_idx = torch.where(~selected)[0]
            for layer in self.language_model.model.layers:
                layer.self_attn.video_idx = video_idx
                layer.self_attn.query_idx = query_idx

            assert selected.sum() != 0
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)

            input_embeds = input_embeds.reshape(B, N, C)
        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids)

        outputs = self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            use_cache=True,
            **generate_kwargs,
        )

        return outputs

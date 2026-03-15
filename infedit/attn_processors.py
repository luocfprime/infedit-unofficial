import enum
import re
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from einops import rearrange, einsum, reduce

from .attn_store import UNetAttentionStore
from .kv_store import ContextStore
from .profiler import profile

_ENABLE_PROFILING = False


class GlobalStepCounter:
    def __init__(self):
        self._step = 0

    @property
    def step(self):
        return self._step

    def update(self, step=None):
        if step is None:
            self._step += 1
        else:
            self._step = step

    def reset(self):
        self._step = 0


class SelfAttnProcessor:
    @enum.unique
    class EditMode(enum.Enum):
        KEYFRAME = 0
        CONTEXT = 1
        DISABLED = 2

    def __init__(
            self,
            attn_path: str,
            use_cfg: bool,
            num_inference_steps: int,
            kv_edit_step_thresh: float,
            q_edit_step_thresh: float,
            global_step_counter: GlobalStepCounter,
            enabled: bool = True
    ):
        """
        Args:
            attn_path:
            use_cfg: whether to use classifier-free guidance
            num_inference_steps: number of inference steps
            kv_edit_step_thresh: threshold for KV editing steps, range [0, 1]
            q_edit_step_thresh: threshold for Q editing steps, range [0, 1]
            global_step_counter:
            enabled:
        """
        self.path_pattern = re.compile(r"UNet2DConditionModel\.(?P<unet_part>\w+)\."
                                       r"(?P<unet_block_idx>\w+)\.attentions\.(?P<attn_idx>\w+)\."
                                       r"transformer_blocks\.(?P<transformer_block_idx>\w+)\."
                                       r"(?P<attn_layer>attn[1-2])")

        self.attn_path = attn_path
        self._use_cfg = use_cfg

        self._num_inference_steps = num_inference_steps

        self._step_counter = global_step_counter

        self.enabled = enabled

        self.kv_edit_step_thresh = kv_edit_step_thresh
        self.q_edit_step_thresh = q_edit_step_thresh

        self.edit_mode = None

        self._kv_store = None

        self._kv_inject_mask = None
        self._kv_inject_k = None
        self._kv_inject_v = None

    def set_kv_store(self, kv_store: ContextStore):
        self._kv_store = kv_store

    def kv_inject(self, mask, new_k, new_v):
        """
        Args:
            mask: 0: keep original, 1: replace with new
            new_k: (bsz * heads), seq_len, dim // heads
            new_v:
        """
        self._kv_inject_mask = mask
        self._kv_inject_k = new_k
        self._kv_inject_v = new_v

    def clear_kv_inject(self):
        self._kv_inject_mask = None
        self._kv_inject_k = None
        self._kv_inject_v = None

    def set_edit_mode(self, edit_mode: EditMode):
        self.edit_mode = self.EditMode(edit_mode)

    @profile("SelfAttnProcessor.__call__", enabled=_ENABLE_PROFILING)
    def __call__(
            self,
            attn: Attention,
            hidden_states: torch.FloatTensor,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            temb: Optional[torch.FloatTensor] = None,
            *args,
            **kwargs,
    ) -> torch.Tensor:
        assert encoder_hidden_states is None, "encoder_hidden_states should be None for self attention"
        if self.enabled:
            assert self.edit_mode is not None, "edit_mode should be set before calling SelfAttnProcessor.__call__"

        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = hidden_states.shape
        branches = 2  # src, tgt
        conditions = 2 if self._use_cfg else 1
        bsz = batch_size // conditions // branches  # this is the actual batch size, i.e. view number

        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        if self.enabled:
            # perform kv injection if needed
            if self._kv_inject_mask is not None:
                key = key * (1 - self._kv_inject_mask) + self._kv_inject_k * self._kv_inject_mask
                value = value * (1 - self._kv_inject_mask) + self._kv_inject_v * self._kv_inject_mask

                key = key.to(query.dtype)
                value = value.to(query.dtype)

                self.clear_kv_inject()

            # apply self attn control here
            query, key, value = self.self_attn_edit(query, key, value, attn.heads)

        if self._kv_store is not None:
            self._kv_store.ctx[self.attn_path] = {"k": key.detach().clone(), "v": value.detach().clone()}

        # keyframe cross view attention
        if (
                self.enabled
                and self.edit_mode == self.EditMode.KEYFRAME
                and self.should_kv_manipulation()
        ):
            def decompose(combined):
                combined = rearrange(combined,
                                     "(conditions branches bsz heads) hw c -> branches (conditions bsz heads) hw c",
                                     conditions=conditions, bsz=bsz, branches=branches)
                src, tgt = combined.chunk(2, dim=0)
                return src.squeeze(0), tgt.squeeze(0)

            def compose(src, tgt):
                combined = torch.stack([src, tgt], dim=0)
                return rearrange(combined,
                                 "branches (conditions bsz heads) hw c -> (conditions branches bsz heads) hw c",
                                 conditions=conditions, bsz=bsz, branches=branches)

            def view_to_seq_len(kv):
                kv = rearrange(kv, "(conditions bsz heads) hw c -> conditions 1 heads (bsz hw) c",
                               conditions=conditions, bsz=bsz)
                kv = kv.expand(-1, bsz, -1, -1, -1)
                return rearrange(kv, "conditions bsz heads bsz_hw c -> (conditions bsz heads) bsz_hw c")

            def cross_view_attn(q, k, v):
                attn_prob = (einsum(q, k, "b hw1 d, b bhw2 d -> b hw1 bhw2") * attn.scale).softmax(dim=-1)
                return einsum(attn_prob, v, "b hw1 bhw2, b bhw2 d -> b hw1 d")

            def self_attn(q, k, v):
                attn_prob = (einsum(q, k, "b hw1 d, b hw2 d -> b hw1 hw2") * attn.scale).softmax(dim=-1)
                return einsum(attn_prob, v, "b hw1 hw2, b hw2 d -> b hw1 d")

            q_src, q_tgt = decompose(query)
            k_src, k_tgt = decompose(key)
            v_src, v_tgt = decompose(value)

            k_tgt = view_to_seq_len(k_tgt)
            v_tgt = view_to_seq_len(v_tgt)

            attn_src = self_attn(q_src, k_src, v_src)
            attn_tgt = cross_view_attn(q_tgt, k_tgt, v_tgt)

            hidden_states = compose(attn_src, attn_tgt)

        else:
            attention_probs = attn.get_attention_scores(query, key, attention_mask)  # (b head) hw seq

            hidden_states = torch.bmm(attention_probs, value)

        hidden_states = attn.batch_to_head_dim(hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)  # noqa

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

    def should_kv_manipulation(self) -> bool:  # apply at later stage
        return self._step_counter.step >= self.kv_edit_step_thresh * self._num_inference_steps

    def should_q_manipulation(self) -> bool:  # apply at early stage
        return self._step_counter.step <= self.q_edit_step_thresh * self._num_inference_steps

    @property
    def layer_idx(self):
        match_dict = self.path_pattern.match(self.attn_path).groupdict()
        unet_part, unet_block_idx = match_dict["unet_part"], match_dict["unet_block_idx"]
        return f"{unet_part}.{unet_block_idx}"

    @profile("SelfAttnProcessor.self_attn_edit", enabled=_ENABLE_PROFILING)
    def self_attn_edit(self, q, k, v, heads):
        """
        Perform Self-Attention Control.

        Potentially edited:
            tgt: k, v

        Returns:
            edited q, k, v
        """
        # qkv: [src_uc, tgt_uc, src_c, tgt_c] or [src, tgt]

        conditions = 2 if self._use_cfg else 1
        branches = 2  # src, tgt
        bsz = q.shape[0] // conditions // branches // heads

        q, k, v = map(
            lambda qkv: rearrange(qkv, "(conditions branches bsz heads) hw c -> conditions branches bsz heads hw c",
                                  conditions=conditions, branches=branches, bsz=bsz, heads=heads),
            [q, k, v]
        )

        (
            (q_src, q_tgt),
            (k_src, k_tgt),
            (v_src, v_tgt)
        ) = map(
            lambda qkv: qkv.chunk(branches, dim=1),
            [q, k, v]
        )

        if self.should_kv_manipulation():
            # check https://github.com/sled-group/InfEdit/issues/22
            k_tgt_new = k_tgt
            v_tgt_new = v_tgt
        else:
            k_tgt_new = k_src  # FIXME?
            v_tgt_new = v_tgt

        if self.edit_mode == self.EditMode.CONTEXT and self.should_kv_manipulation():
            # replace with attn from first view in batch
            def replace_with_first_view(kv):
                first = kv[:, :, 0, ...].unsqueeze(2).expand_as(kv)
                return first

            k_tgt_new = replace_with_first_view(k_tgt_new)
            v_tgt_new = replace_with_first_view(v_tgt_new)

        # replace q_tgt with q_src at early stage
        if self.should_q_manipulation():
            q_tgt = q_src

        def pack(src, tgt):
            return rearrange(
                torch.cat([src, tgt], dim=1),
                "conditions branches bsz heads hw c -> (conditions branches bsz heads) hw c"
            )

        return (
            pack(q_src, q_tgt),
            pack(k_src, k_tgt_new),
            pack(v_src, v_tgt_new)
        )

    def reset_step_counter(self):
        self._step_counter.reset()


class CrossAttnProcessor:
    def __init__(
            self,
            attn_path: str,
            use_cfg: bool,
            num_inference_steps: int,
            edit_step_thresh: float,
            global_step_counter: GlobalStepCounter,
            mapper,
            tgt_to_src_mask,
            enabled: bool = True
    ):
        """
        Args:
            attn_path:
            use_cfg: whether to use classifier-free guidance
            num_inference_steps: number of inference steps
            edit_step_thresh: threshold for editing steps, range [0, 1]
            global_step_counter:
            mapper:
            tgt_to_src_mask:
            enabled:
        """
        self.attn_path = attn_path
        self._use_cfg = use_cfg

        self._num_inference_steps = num_inference_steps
        self._step_counter = global_step_counter

        self.edit_step_thresh = edit_step_thresh
        self._attn_store = None

        self.mapper = mapper

        self.tgt_to_src_mask = tgt_to_src_mask

        self.masked_temperature = None
        self.attn_mask = None

        self.enabled = enabled

    def set_attention_store(self, attn_store: UNetAttentionStore):
        self._attn_store = attn_store

    def set_masked_temperature(self, masked_temperature, mask):
        """

        Args:
            masked_temperature: float [0, 1]
            mask: (bsz, 1, H, W), binary mask

        Returns:

        """
        self.masked_temperature = masked_temperature
        self.attn_mask = mask

    @profile("CrossAttnProcessor.__call__", enabled=_ENABLE_PROFILING)
    def __call__(
            self,
            attn: Attention,
            hidden_states: torch.FloatTensor,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            temb: Optional[torch.FloatTensor] = None,
            *args,
            **kwargs,
    ) -> torch.Tensor:
        assert encoder_hidden_states is not None, "encoder_hidden_states is required for cross attention"

        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = encoder_hidden_states.shape

        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)  # (b head) hw seq

        # apply cross attn control here
        if self.enabled:
            attention_probs = self.cross_attn_edit(attention_probs, attn.heads)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)  # noqa

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

    def should_apply(self) -> bool:
        return self._step_counter.step <= self.edit_step_thresh * self._num_inference_steps  # apply at early stage

    def reset_step_counter(self):
        self._step_counter.reset()

    def apply_temperature_attn_masking(self, attn_tgt, mapper_mask):
        """

        Args:
            attn_tgt: (bsz, heads, hw, seq)
            mapper_mask: (bsz, seq) mask[b, i] = 1 iff. tgt_prompt[b, i] = src_prompt[b, mapper[b, i]]

        Returns:

        """
        bsz, heads, hw, seq = attn_tgt.shape
        device = attn_tgt.device
        dtype = attn_tgt.dtype

        h = w = int(hw ** 0.5)
        attn_mask = F.interpolate(self.attn_mask, size=(h, w), mode="bilinear", align_corners=False)
        attn_mask = rearrange(attn_mask, "b 1 h w -> b 1 (h w) 1").to(device=device, dtype=dtype)
        attn_tgt_keyword = (attn_tgt + reduce(attn_tgt, "b h hw seq -> b h 1 seq", "mean") * self.masked_temperature) * attn_mask * (1 - mapper_mask[:, None, None, :])

        attn_tgt = attn_tgt_keyword + attn_tgt * mapper_mask[:, None, None, :]

        return attn_tgt

    @staticmethod
    def replace_cross_attn(attn_src, attn_tgt, mapper, mask):
        """
        Replace attn_tgt with attn_src according to mapper and mask.
        Args:
            attn_src: (bsz, heads, hw, seq)
            attn_tgt:
            mapper: (bsz, seq) mapper: tgt_idx -> src_idx; mapper[b, i] = j, iff. tgt_prompt[b, i] = src_prompt[b, j]
            mask: (bsz, seq) mask[b, i] = 1 iff. tgt_prompt[b, i] = src_prompt[b, mapper[b, i]]
        Returns:
            (bsz, heads, hw, seq)
        """
        bsz, heads, hw, seq = attn_src.shape
        mapper[mapper < 0] = 0  # replace -1 with 0. since mask will be applied, this is fine

        # gathered_attn_src[b][h][hw][seq] = attn_src[b][h][hw][mapper[b][seq]]
        gathered_attn_src = torch.gather(
            attn_src,
            dim=3,
            index=mapper[:, None, None, :].expand(bsz, heads, hw, seq)
        )  # [b,:,:,i] matches tgt_prompt[b, i]

        attn_tgt_replaced = mask[:, None, None, :] * gathered_attn_src + (1 - mask)[:, None, None, :] * attn_tgt

        return attn_tgt_replaced

    @profile("CrossAttnProcessor.cross_attn_edit", enabled=_ENABLE_PROFILING)
    def cross_attn_edit(self, attention_probs, heads):
        conditions = 2 if self._use_cfg else 1
        branches = 2  # src, tgt
        bsz = attention_probs.shape[0] // conditions // branches // heads
        _, hw, seq = attention_probs.shape

        attention_probs_ = rearrange(attention_probs,
                                     "(conditions branches bsz heads) hw seq -> conditions branches bsz heads hw seq",
                                     conditions=conditions, branches=branches, bsz=bsz, heads=heads)

        if self._use_cfg:
            attention_probs_uncond, attention_probs_cond = attention_probs_.chunk(2, dim=0)
        else:
            attention_probs_cond = attention_probs_

        attn_src, attn_tgt = attention_probs_cond.chunk(branches, dim=1)

        # remove cond and branch dim
        attn_src, attn_tgt = map(
            lambda attn: rearrange(attn, "1 1 bsz heads hw seq -> bsz heads hw seq"),
            [attn_src, attn_tgt]
        )

        if self.attn_mask is not None:
            attn_tgt = self.apply_temperature_attn_masking(attn_tgt, self.tgt_to_src_mask)

        # (bsz, heads, hw, seq)
        tgt_mix_src = self.replace_cross_attn(attn_src, attn_tgt, self.mapper, self.tgt_to_src_mask)

        if self._attn_store is not None and hw <= 32 ** 2:  # avoid memory overhead
            self._attn_store.attentions[self.attn_path] = tgt_mix_src  # bsz, heads, hw, seq

        if not self.should_apply():
            return attention_probs  # no change
        #                    1  br bs hd hw seq ---------------> 1    bs hd hw seq
        attention_probs_cond[:, 1, :, :, :, :] = tgt_mix_src[None, :, :, :, :]

        if self._use_cfg:
            attention_probs_[1:, :, :, :, :, :] = attention_probs_cond
        else:
            attention_probs_ = attention_probs_cond

        return rearrange(attention_probs_,
                         "conditions branches bsz heads hw seq -> (conditions branches bsz heads) hw seq")


def get_attention_layers(module):
    """Returns: attn module, attn module path."""

    def get_attention_recursive(m, path):
        for name, child in m.named_children():
            child_path = f"{path}.{name}"
            if child.__class__.__name__ == "Attention":
                yield child_path, child
            elif hasattr(m, 'children'):
                yield from get_attention_recursive(child, child_path)

    return get_attention_recursive(module, module.__class__.__name__)


def register_attn_processor_(
        unet,
        use_cfg,
        num_inference_steps,
        self_kv_edit_step_thresh: float,
        self_q_edit_step_thresh: float,
        cross_edit_step_thresh: float,
        global_step_counter: GlobalStepCounter,
        mapper,
        tgt_to_src_mask
):
    """
    Register attention processors for UNet2DConditionModel in-place.
    """
    # path pattern: r"UNet2DConditionModel\.(?P<unet_part>\w+)\.(?P<unet_block_idx>\w+)\.attentions\.(?P<attn_idx>\w+)\.transformer_blocks\.(?P<transformer_block_idx>\w+)\.(?P<attn_layer>attn[1-2])"

    self_attn_pattern = re.compile(r".*\.attn1")  # **.attn1
    cross_attn_pattern = re.compile(r".*\.attn2")  # **.attn2

    self_attn_processors = {}
    cross_attn_processors = {}

    for path, attention in get_attention_layers(unet):
        if self_attn_pattern.match(path):
            processor = SelfAttnProcessor(
                attn_path=path,
                use_cfg=use_cfg,
                num_inference_steps=num_inference_steps,
                kv_edit_step_thresh=self_kv_edit_step_thresh,
                q_edit_step_thresh=self_q_edit_step_thresh,
                global_step_counter=global_step_counter
            )
            attention.set_processor(processor)
            self_attn_processors[path] = processor

        elif cross_attn_pattern.match(path):
            processor = CrossAttnProcessor(
                attn_path=path,
                use_cfg=use_cfg,
                num_inference_steps=num_inference_steps,
                edit_step_thresh=cross_edit_step_thresh,
                global_step_counter=global_step_counter,
                mapper=mapper,
                tgt_to_src_mask=tgt_to_src_mask
            )
            # processor.set_attention_store(attn_store)
            attention.set_processor(processor)
            cross_attn_processors[path] = processor

    return unet, self_attn_processors, cross_attn_processors

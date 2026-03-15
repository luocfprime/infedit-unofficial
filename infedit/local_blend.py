import re

import torch
import torch.nn.functional as F
from einops import rearrange, reduce

from .attn_store import UNetAttentionStore


class LocalBlend:
    def __init__(
            self,
            attn_store: UNetAttentionStore,
            src_highlight_mask,
            tgt_highlight_mask,
            thresh_src,
            thresh_tgt
    ):
        raise NotImplementedError("This class has not been refactored yet.")  # FIXME: remove mutual branch

        self._attn_store = attn_store

        self._src_highlight_mask = self.mask_bos_eos_to_zero_(src_highlight_mask.clone())
        self._tgt_highlight_mask = self.mask_bos_eos_to_zero_(tgt_highlight_mask.clone())

        self._thresh_src = thresh_src
        self._thresh_tgt = thresh_tgt

    @staticmethod
    def mask_bos_eos_to_zero_(mask):
        """Set <BOS> and <EOS> tokens to 0, as it may lead to confusing results"""
        mask[:, 0] = 0  # shape: (1, 77)
        if 1 in mask:
            last_1_idx = (mask.squeeze() == 1).nonzero(as_tuple=True)[0][-1]
            mask[:, last_1_idx] = 0
        return mask


    def get_cross_attn_map(self):
        pattern = re.compile(
            r"UNet2DConditionModel\.(?P<unet_part>\w+)\.(?P<unet_block_idx>\d+)\.attentions\.(?P<attn_idx>\d+)\.transformer_blocks\.(?P<transformer_block_idx>\d+)\.attn2"
        )

        def recursive_decompose_(d, k, v, decomposed_key_dtype=int):
            """decompose key into a hierarchy split by "." and assign value to the last key in nested dict"""
            root, *rest = k.split(".")
            root = decomposed_key_dtype(root)
            if rest:
                d.setdefault(root, {})
                recursive_decompose_(d[root], ".".join(rest), v)
            else:
                d[root] = v

        def recursive_sort_(d):
            """sort nested dict at each level"""
            for k, v in d.items():
                if isinstance(v, dict):
                    d[k] = recursive_sort_(v)
            return dict(sorted(d.items()))

        def flatten(d):
            """flatten nested dict"""
            for k, v in d.items():
                if isinstance(v, dict):
                    yield from flatten(v)
                else:
                    yield v

        hierarchy = {}

        for path, attn_map in self._attn_store.attentions.items():
            if match := pattern.match(path):  # if found cross attn we are looking for
                groups = match.groupdict()

                hierarchy.setdefault(groups["unet_part"], {})
                key = f"{groups['unet_block_idx']}.{groups['attn_idx']}.{groups['transformer_block_idx']}"

                recursive_decompose_(hierarchy[groups["unet_part"]], key, attn_map)

        recursive_sort_(hierarchy)  # sort so that layers are in order

        result = {}
        for unet_part, nested_dict in hierarchy.items():  # flatten nested dict to a list at top level
            result[unet_part] = list(flatten(nested_dict))

        return result

    @staticmethod
    def get_mask(attn_maps, token_mask, thresh):
        """
        Args:
            attn_maps: (b, layers * heads, h, w, seq)
            token_mask: (1, 77)
            thresh: int
        Returns:
            mask: (b, h, w)
        """
        attn_maps = attn_maps * token_mask[:, None, None, None, :]  # (b, layers * heads, h, w, seq)
        attn_maps = attn_maps.mean(dim=1)  # avg over layers and heads (b, h, w, seq)
        attn_maps = attn_maps.max(dim=-1).values  # (b, h, w)
        attn_maps /= reduce(attn_maps, "b h w -> b 1 1", "max")  # normalize

        # from sds_2d.utils.log import show_image  # FIXME: remove
        # show_image(attn_maps[0].cpu().float())

        mask = attn_maps > thresh
        return mask

    def callback(self, step_idx, t, x_src, x_tgt, x_mutual):
        bsz, dim, h, w = x_src.shape

        attn_maps_dict = self.get_cross_attn_map()
        maps = attn_maps_dict["down_blocks"][2:4] + attn_maps_dict["up_blocks"][:3]  # element shape:

        def _align_map(attn_map):
            nb, heads, hw, seq = attn_map.shape
            map_h = map_w = int(hw ** 0.5)
            attn_map = rearrange(attn_map, "nb heads (h w) seq -> (nb heads) seq h w", h=map_h, w=map_w)
            attn_map = F.interpolate(attn_map, size=(h, w), mode="bilinear", align_corners=False)
            attn_map = rearrange(attn_map, "(nb heads) seq h w -> nb heads h w seq", nb=nb, heads=heads)
            return attn_map

        maps = [_align_map(attn_map) for attn_map in maps]
        maps = torch.cat(maps, dim=1)  # (2*b, layers * heads, h, w, seq)
        tgt_mix_src, tgt_mix_mutual = maps.chunk(2, dim=0)

        # TODO: check https://github.com/sled-group/InfEdit/issues/22
        attn_mask_src = self.get_mask(tgt_mix_src, self._src_highlight_mask, self._thresh_src)[:, None, :, :]
        # attn_mask_tgt = self.get_mask(tgt_mix_mutual, self._tgt_highlight_mask, self._thresh_tgt)[:, None, :, :].float()  # TODO: refactor this since mutual is useless
        attn_mask_tgt = self.get_mask(tgt_mix_src, self._tgt_highlight_mask, self._thresh_tgt)[:, None, :, :]

        # x_tgt = (1 - attn_mask_tgt + attn_mask_src) * x_src + (attn_mask_tgt - attn_mask_src) * x_tgt
        x_tgt = ~(attn_mask_tgt | attn_mask_src) * x_src + (attn_mask_tgt | attn_mask_src) * x_tgt  # P2P rather than infedit

        # joint_mask = attn_mask_tgt | attn_mask_src

        # from sds_2d.utils.log import show_image  # FIXME: remove
        # show_image(joint_mask[0].cpu().float())

        self._attn_store.clear()

        return x_tgt

from collections import defaultdict

import torch
from einops import rearrange

from .kv_store import ContextStore


class KVViews(dict):
    """
    A class to store ctx for each view. Split/merge ctx by view indices.
    """

    def __setitem__(self, view_indices, kv_tensor):
        """
        Args:
            view_indices: (N, )
            kv_tensor: (N, ...)
        """
        for view_idx, kv in zip(view_indices, kv_tensor):
            super().__setitem__(int(view_idx), kv)

    def __getitem__(self, view_indices):
        """
        Args:
            view_indices: (N, )
        Returns:
            (N, ...)
        """
        if isinstance(view_indices, int):
            return super().__getitem__(int(view_indices))

        for view_idx in view_indices:
            if int(view_idx) not in self:
                raise KeyError(f"No kv found for view {int(view_idx)}")

        return torch.stack([super(KVViews, self).__getitem__(int(view_idx)) for view_idx in view_indices])

    def get_with_zero_padding(self, view_indices):
        """
        If all views are not found, raise KeyError. Else, pad the missing view with zeros.
        Args:
            view_indices:

        Returns:

        """
        # stored_indices = set(self.keys())
        # view_indices = set(view_indices.tolist())
        # found_indices = stored_indices.intersection(view_indices)

        view_indices = set(view_indices.tolist())
        stored_indices = set(self.keys())
        found_indices = list(view_indices.intersection(stored_indices))

        if len(found_indices) == 0:
            raise KeyError("No kv found for any view in view_indices")

        sample = super().__getitem__(int(found_indices[0]))  # a sample to check shape and dtype and device

        kv_tensor = []
        for view_idx in view_indices:
            if view_idx in stored_indices:
                kv_tensor.append(super().__getitem__(int(view_idx)))
            else:  # pad with zeros
                kv_tensor.append(torch.zeros(sample.shape, dtype=sample.dtype, device=sample.device))

        return torch.stack(kv_tensor), found_indices


class OverlapKVInject:
    def __init__(
            self,
            self_attn_processors: dict,
            total_views: int,
            use_cfg: bool = True,
            branches: int = 2,
            enabled: bool = True
    ):
        """
        Inject KV for overlapping views across contexts.
        Args:
            self_attn_processors: dict: {path: attn_processor}
            total_views: int: total number of views
            branches: int:
            use_cfg: bool: whether to use classifier-free guidance
            enabled:
        """
        self.self_attn_processors = self_attn_processors
        self.kv_store = None

        self.conditions = 2 if use_cfg else 1
        self.branches = branches

        self.total_views = total_views

        self.k_per_view = defaultdict(KVViews)
        self.v_per_view = defaultdict(KVViews)

        self.enabled = enabled

    def reset_kv_store(self):
        """
        Run this function at beginning of each diffusion step. Once per step (not per context window).
        """
        if not self.enabled:
            return

        kv_store = ContextStore()
        for attn_processor in self.self_attn_processors.values():
            attn_processor.set_kv_store(kv_store)

        self.kv_store = kv_store
        self.k_per_view.clear()
        self.v_per_view.clear()

    def split_kv_store(self, view_indices):
        """
        Run this function at end of each context.
        """
        if not self.enabled:
            return

        for path, kv_dict in self.kv_store.ctx.items():
            k = kv_dict["k"]
            v = kv_dict["v"]

            views = len(view_indices)

            k, v = map(
                lambda kv: rearrange(kv,
                                     "(cond br views head) seq ch -> views (cond br head) seq ch",
                                     cond=self.conditions, br=self.branches, views=views),
                (k, v)
            )

            self.k_per_view[path][view_indices] = k
            self.v_per_view[path][view_indices] = v

    def inject(self, view_indices):
        """
        Cross-view attn key-value injection.
        Run this function before processing each context.
        Args:
            view_indices: (N, )
        """
        if not self.enabled:
            return

        conditions = self.conditions
        branches = self.branches
        views = len(view_indices)

        for path, attn_processor in self.self_attn_processors.items():
            try:
                k, found_indices = self.k_per_view[path].get_with_zero_padding(view_indices)
                v, _ = self.v_per_view[path].get_with_zero_padding(view_indices)

                k, v = map(
                    lambda kv: rearrange(kv,
                                         "views (cond br head) seq ch -> (cond br views head) seq ch",
                                         cond=conditions, br=branches).detach().clone(),
                    (k, v)
                )

                # set mask for overlapping views
                mask = rearrange(torch.zeros(k.shape[0], 1, 1),
                                 "(cond br views head) 1 1 -> views (cond br head) 1 1",
                                 cond=conditions, br=branches, views=views)

                for i, view_idx in enumerate(view_indices):
                    if int(view_idx) in found_indices:
                        mask[i] = 1

                mask = rearrange(mask, "views (cond br head) 1 1 -> (cond br views head) 1 1",
                                 cond=conditions, br=branches)

                mask = mask.to(k.device)

                attn_processor.kv_inject(mask, k, v)
            except KeyError:  # if not single kv is not found, skip
                pass

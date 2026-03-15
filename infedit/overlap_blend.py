from collections import defaultdict

import torch


class IntDefaultDict(defaultdict):
    """
    A class to convert key to int before accessing the dictionary.
    A common use case is to convert torch.Tensor to int before accessing the dictionary.
    """

    @staticmethod
    def to_int(key):
        try:
            return int(key)
        except ValueError:
            raise ValueError(f"Key must be convertible to int, got {key}")

    def __getitem__(self, key):
        return super().__getitem__(self.to_int(key))

    def __setitem__(self, key, value):
        super().__setitem__(self.to_int(key), value)


class StepDict(IntDefaultDict):
    """
    A class to ensure that only the top-k keys are accessed.
    Used to store diffusion-step so that only the latest step is accessed.
    """

    def __init__(self, default_factory=None, top_k=2):
        """
        Args:
            default_factory:
            top_k: The number of keys to store.
        """
        self.top_k = top_k
        super().__init__(default_factory)

    @property
    def top_k_keys(self):
        keys = sorted(self.keys())
        if len(keys) <= self.top_k:
            return keys
        return keys[-self.top_k:]

    def __getitem__(self, key):
        key = self.to_int(key)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        key = self.to_int(key)
        super().__setitem__(key, value)
        top_k_keys = self.top_k_keys  # eliminate keys with smaller values
        current_keys = list(self.keys())
        for k in current_keys:
            if k not in top_k_keys:
                del self[k]


class OverlapBlend:
    def __init__(self):
        self._latent_store = IntDefaultDict(lambda: StepDict(list))  # {view_idx: {step: [latent]}}

    def append(self, view_indices, step, latents):
        """
        Append the latents to the store.
        Args:
            view_indices: (N, )
            step:
            latents: (N, d, H, W)

        Returns:

        """
        for view_idx, latent in zip(view_indices, latents):
            self._latent_store[view_idx][step].append(latent)

    def get(self, view_indices, step):
        """
        average over stored latents
        Args:
            view_indices: (N, )
            step:
        Returns:
            (N, d, H, W)
        """
        latents = []
        for view_idx in view_indices:
            latents.append(torch.mean(torch.stack(self._latent_store[view_idx][step]), dim=0))  # TODO: uncomment
            # latents.append(self._latent_store[view_idx][step][0])
        return torch.stack(latents)

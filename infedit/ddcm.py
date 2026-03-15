from warnings import warn

import torch


def get_churned_step_to_inference_step_mapper_fn(churn_indices, num_inference_steps):
    """
    Args:
        churned_step: int, the step to be converted
        churn_indices: list of tuples of (int, int), the indices of the churned steps

    Returns:
        a mapping function from churned step to inference step
    """
    timestep_ind = torch.arange(num_inference_steps)
    mapped = churn(timestep_ind, churn_indices, mode="indices")
    return lambda churned_step: mapped[churned_step].item() if churned_step < len(mapped) else mapped[-1].item()


def get_check_churning_fn(churn_indices, num_inference_steps, include_last=True):
    """

    Args:
        churn_indices:
        num_inference_steps:
        include_last: if true, use non-decreasing. else, use strictly increasing

    Returns:

    """
    timestep_ind = torch.arange(num_inference_steps)
    churned_ind = churn(timestep_ind, churn_indices, mode="indices")

    def is_churning(churned_step):
        if churned_step >= len(churned_ind):
            return False
        if include_last:  # non-decreasing
            return not (churned_ind[:churned_step] <= churned_ind[churned_step]).all()
        else:  # strictly increasing
            return not (churned_ind[:churned_step] < churned_ind[churned_step]).all()

    return is_churning


def churn(timesteps: torch.Tensor, churn_indices, mode="indices"):
    """
    Args:
        timesteps:
        churn_indices:
        mode: one of "indices" or "portion"

    Returns:
    """
    device = timesteps.device
    dtype = timesteps.dtype
    timesteps = list(timesteps)
    new_timesteps = []
    for l, r in churn_indices:
        if mode == "portion":
            l_ = int(len(timesteps) * l)
            r_ = int(len(timesteps) * r)
        else:
            l_, r_ = l, r
        new_timesteps.extend(timesteps[l_: r_ + 1])
    return torch.tensor(new_timesteps, device=device, dtype=dtype)


def churn_timesteps(timesteps: torch.Tensor, start_at: int = 0, denoise_interval: int = 1, churn_interval: int = 0):
    assert denoise_interval >= churn_interval
    device = timesteps.device
    dtype = timesteps.dtype
    timesteps = list(timesteps)
    new_timesteps = timesteps[:start_at]
    for i in range(start_at, len(timesteps),
                   denoise_interval):  # denoise "denoise_interval" steps, then churn "churn_interval" steps
        new_timesteps.extend(timesteps[i: i + denoise_interval])
        new_timesteps.extend(timesteps[i + denoise_interval - churn_interval: i + denoise_interval])

    return torch.tensor(new_timesteps, device=device, dtype=dtype)


class DDCM:
    def __init__(self, timesteps, alphas_cumprod, eta=1.0):
        self.timesteps = timesteps
        self.alphas_cumprod = alphas_cumprod
        self.eta = eta

    def to(self, device):
        self.timesteps = self.timesteps.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def get_coefficients(self, t):
        """Compute related coefficients in algorithm for the current timestep t."""
        timesteps = self.timesteps
        alphas_cumprod = self.alphas_cumprod
        eta = self.eta

        t_index = timesteps.eq(t).nonzero(as_tuple=True)[0][0]
        if t_index >= len(timesteps) - 1:
            warn(f"timestep is out of bounds, perhaps t is too small, using the last timestep instead.")
            t_index = len(timesteps) - 2

        prev_t = timesteps[t_index + 1]

        alpha_prod_t = alphas_cumprod[t]
        alpha_prod_t_prev = (
            alphas_cumprod[prev_t] if prev_t >= 0 else alphas_cumprod[0]
        )
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        variance = beta_prod_t_prev  # variance next
        std_dev_t = eta * variance ** 0.5

        variance_current = beta_prod_t
        std_dev_t_current = eta * variance_current ** 0.5

        return {
            "t_index": t_index,
            "prev_t": prev_t,
            "alpha_prod_t": alpha_prod_t,
            "alpha_prod_t_prev": alpha_prod_t_prev,
            "beta_prod_t": beta_prod_t,
            "beta_prod_t_prev": beta_prod_t_prev,
            "variance": variance,
            "std_dev_t": std_dev_t,
            "variance_current": variance_current,
            "std_dev_t_current": std_dev_t_current
        }

    def stage_1(
            self,
            x_src,
            x_tgt,
            t: int,
            e_src,
            e_tgt,
            x_src_0,
            *,
            use_ddcm=True,
            return_cons_pred=False
    ):
        """
        Stage I of the DDCM algorithm.
        Args:
            x_src: source latent at t
            x_tgt: target latent at t
            t: current timestep
            e_src: source noise pred
            e_tgt: target noise pred
            x_src_0: clean latent
            use_ddcm: True to use DDCM. False to use LCM sample
            return_cons_pred: True to return predictions by LCM

        Returns:
            pred_x0: denoised consistency target latent at t=0 (z^{tgt}_0 in Algorithm 2 in the paper)
            dir_xt: direction of target latent at t-1 (0 when eta=1)
        """
        (
            t_index,
            prev_t,
            alpha_prod_t,
            alpha_prod_t_prev,
            beta_prod_t,
            beta_prod_t_prev,
            variance,
            std_dev_t,
            variance_current,
            std_dev_t_current
        ) = self.get_coefficients(t).values()

        e_c = (x_src - alpha_prod_t ** 0.5 * x_src_0) / (1 - alpha_prod_t) ** 0.5  # \epsilon^{cons}

        if use_ddcm:
            pred_x0 = x_src_0 + ((x_tgt - x_src) - beta_prod_t ** 0.5 * (e_tgt - e_src)) / alpha_prod_t ** 0.5
            eps = (e_tgt - e_src) + e_c  # the third argument of f_\theta(z^{tgt}, t_n, eps) in Algorithm 2 in the paper
            dir_xt = max(beta_prod_t_prev - std_dev_t ** 2, 0) ** 0.5 * eps  # 0 when eta=1 (default)
        else:
            pred_x0 = (x_tgt - beta_prod_t ** 0.5 * e_tgt) / alpha_prod_t ** 0.5
            dir_xt = torch.zeros_like(x_tgt)

        if return_cons_pred:
            x_src_cons = (x_src - beta_prod_t ** 0.5 * e_src) / alpha_prod_t ** 0.5
            x_tgt_cons = (x_tgt - beta_prod_t ** 0.5 * e_tgt) / alpha_prod_t ** 0.5
            return pred_x0, dir_xt, x_src_cons, x_tgt_cons

        return pred_x0, dir_xt

    def stage_2(
            self,
            x_src_0,
            x_tgt_0,
            dir_xt,
            t: int,
            noise
    ):
        """
        Stage II of the DDCM algorithm.
        Args:
            x_src_0: clean latent
            x_tgt_0: target latent at t=0 (from part I or from render)
            dir_xt: from part I
            t: current timestep
            noise: noise to be added for non-deterministic sampling

        Returns:
            prev_x_src: source noisy latent at t - 1
            prev_x_tgt: target noisy latent at t - 1
        """
        (
            t_index,
            prev_t,
            alpha_prod_t,
            alpha_prod_t_prev,
            beta_prod_t,
            beta_prod_t_prev,
            variance,
            std_dev_t,
            variance_current,
            std_dev_t_current
        ) = self.get_coefficients(t).values()

        noise = std_dev_t * noise

        # Noise is not used for one-step sampling.
        if len(self.timesteps) > 1:
            prev_x_tgt = alpha_prod_t_prev ** 0.5 * x_tgt_0 + dir_xt + noise
            prev_x_src = alpha_prod_t_prev ** 0.5 * x_src_0 + dir_xt + noise
        else:
            prev_x_tgt = x_tgt_0
            prev_x_src = x_src_0

        return prev_x_src, prev_x_tgt

    def __call__(self,
                 x_s,
                 x_t,
                 t: int,
                 e_s,
                 e_t,
                 x_0,
                 noise,
                 *,
                 use_ddcm=True
                 ):
        pred_x0, dir_xt = self.stage_1(
            x_s, x_t, t, e_s, e_t, x_0, use_ddcm=use_ddcm
        )

        prev_x_src, prev_x_tgt = self.stage_2(
            x_0, pred_x0, dir_xt, t, noise
        )

        return prev_x_src, prev_x_tgt, pred_x0

    def add_noise(
            self,
            x_src_0,
            x_tgt_0,
            dir_xt,
            t: int,
            noise
    ):
        """
        Resembles Stage II of the DDCM algorithm. Difference is that stage_2() returns the previous latent
        while this function returns the noisy latent at the current timestep.
        Args:
            x_src_0: clean latent
            x_tgt_0: target latent at t=0 (from part I or from render)
            dir_xt: from part I
            t: current timestep
            noise: noise to be added for non-deterministic sampling

        Returns:
            noised_x_src: source noisy latent at t - 1
            noised_x_tgt: target noisy latent at t - 1
        """
        (
            t_index,
            prev_t,
            alpha_prod_t,
            alpha_prod_t_prev,
            beta_prod_t,
            beta_prod_t_prev,
            variance,
            std_dev_t,
            variance_current,
            std_dev_t_current
        ) = self.get_coefficients(t).values()

        noise = std_dev_t_current * noise

        if len(self.timesteps) > 1:
            noised_x_tgt = alpha_prod_t ** 0.5 * x_tgt_0 + dir_xt + noise
            noised_x_src = alpha_prod_t ** 0.5 * x_src_0 + dir_xt + noise
        else:
            noised_x_tgt = x_tgt_0
            noised_x_src = x_src_0

        return noised_x_src, noised_x_tgt

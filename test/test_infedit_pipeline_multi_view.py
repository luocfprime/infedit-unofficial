import os

os.environ["HF_HOME"] = ".cache/huggingface"
os.environ["TORCH_HOME"] = ".cache"

import torch
from typing import List
from pathlib import Path
from diffusers.utils import load_image
from diffusers import LCMScheduler

from einops import rearrange
from torchvision.transforms import ToTensor, ToPILImage
from torchvision.utils import make_grid
from sds_2d.utils.log import show_image
from sds_2d.utils.misc import step_check
from sds_2d.utils.stable_diffusion import decode_latents

from infedit.pipeline_infedit import InfEditPipeline

device = torch.device(os.getenv("INFEDIT_DEVICE", "cuda"))

pipe_kwargs = {
    "safety_checker": None,
    "feature_extractor": None,
    "requires_safety_checker": False,
    "torch_dtype": torch.float16,
    "cache_dir": ".cache",
}

# pipe = InfEditPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base")
pipe = InfEditPipeline.from_pretrained("SimianLuo/LCM_Dreamshaper_v7", **pipe_kwargs)

# pipe = InfEditPipeline.from_pretrained("Lykon/dreamshaper-7", **pipe_kwargs)
# pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
# pipe.fuse_lora()

pipe = pipe.to(device)

pipe.safety_checker = None

# torch.set_default_device(device)

# src_img = load_image("../imgs/corgi.png")

# src_img = load_image("../imgs/face0.png")
# src_img = load_image("../imgs/face2.png")

max_num_imgs = 4

# src_imgs = []
# for i, p in enumerate(sorted(
#         list(Path("../imgs").glob("view*.png")), key=lambda x: int(x.stem.split("view")[1])
# )):
#     if i >= max_num_imgs:
#         break
#     src_imgs.append(load_image(str(p)))

src_imgs = [
    load_image("../imgs/view0.png"),
    load_image("../imgs/view4.png"),
    load_image("../imgs/view8.png"),
    load_image("../imgs/view12.png"),
]

print(f"len(src_imgs): {len(src_imgs)}")

rec_pred_x0 = []
rec_pred_xm = []
rec_tgt = []
rec_noise_pred = []
rec_latents_prev = []
rec_timestep = []

num_inference_steps = 20
log_interval = num_inference_steps // 5


def record_intermediate_latents_callback(i, t, pred_x0, pred_xm, latents, noise_pred, latents_prev):
    if step_check(i, log_interval, run_at_zero=True):
        rec_pred_x0.append(pred_x0)
        rec_pred_xm.append(pred_xm)
        rec_tgt.append(latents)
        rec_timestep.append(t)
        rec_noise_pred.append(noise_pred)
        rec_latents_prev.append(latents_prev)
    return dict()


images = pipe(source_prompt="a face of a person",
              prompt="a face of a bronze statue",
              positive_prompt="",
              negative_prompt="",
              prompt_highlight="",
              source_prompt_highlight="",
              self_edit_step_thresh=0.3,  # 0.7,  # higher, the LESS step it will be applied  (apply at later stage)
              cross_edit_step_thresh=0.7,  # higher, the MORE steps it will be applied  (apply at earlier stage)
              thresh_src=0.6,  # for local blend
              thresh_tgt=0.6,
              enable_attn_control=True,
              enable_local_blend=False,
              image=src_imgs,
              num_inference_steps=num_inference_steps,
              num_images_per_prompt=len(src_imgs),
              eta=1.,
              strength=1.0,
              guidance_scale=2.5,  # 3.5,  # tgt
              source_guidance_scale=1.0,  # 2.5,
              denoise_model=True,
              output_type="pt",
              callback_on_step_end=record_intermediate_latents_callback,
              callback_on_step_end_tensor_inputs=["pred_x0", "pred_xm", "latents", "noise_pred", "latents_prev"],
              ).images


def batch_decode(latents: List[torch.Tensor], vae):
    for latent in latents:
        yield decode_latents(latent, vae).detach().cpu()


rec_pred_x0 = torch.cat(list(batch_decode(rec_pred_x0, pipe.vae)), dim=0)  # (t views, C, H, W)]
# rec_pred_xm = torch.cat(list(batch_decode(rec_pred_xm, pipe.vae)), dim=0)
# rec_tgt = torch.cat(list(batch_decode(rec_tgt, pipe.vae)), dim=0)

# rec_tgt_denoised = []
# for t, noise_pred, latent in zip(rec_timestep, rec_noise_pred, rec_latents_prev):
#     if isinstance(pipe.scheduler, LCMScheduler):
#         _, denoised = pipe.scheduler.step(noise_pred, t, latent, return_dict=False)
#     else:
#         denoised = pipe.scheduler.step(noise_pred, t, latent)
#     rec_tgt_denoised.append(decode_latents(denoised, pipe.vae).detach().cpu())
# rec_tgt_denoised = torch.cat(rec_tgt_denoised, dim=0)

# # row 1: tgt x0, row 2: mutual x0, row 3: tgt noisy latent, row 4: tgt x0 denoised (by LCM or SD)
# show_image(
#     rearrange(
#         torch.cat([rec_pred_x0, rec_pred_xm, rec_tgt, rec_tgt_denoised], dim=0),
#         "(category steps) C H W -> C (category H) (steps W)", category=4
#     )
# )

# show_image(make_grid(
#     torch.cat([ToTensor()(src_img).unsqueeze(0).cpu(), images.cpu()], dim=0),
#     nrow=2,
# ))

grid = rearrange(
    rec_pred_x0,
    "(t views) C H W -> C (views H) (t W)", views=len(src_imgs)
)
src_imgs_grid = rearrange(
    torch.cat([ToTensor()(img).unsqueeze(0).cpu() for img in src_imgs], dim=0),
    "views C H W -> C (views H) W", views=len(src_imgs)
)

img = make_grid(
        torch.cat([src_imgs_grid, grid], dim=2),  # cat along W
        nrow=2,
    )

# show_image(img)

output_dir = Path("../tmp")
output_dir.mkdir(parents=True, exist_ok=True)
ToPILImage()(img).save(output_dir / "output.png")

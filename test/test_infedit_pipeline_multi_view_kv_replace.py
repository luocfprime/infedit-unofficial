import os

os.environ["HF_HOME"] = ".cache/huggingface"
os.environ["TORCH_HOME"] = ".cache"
import time
import torch
from typing import List
from pathlib import Path
from diffusers.utils import load_image

from einops import rearrange
from torchvision.transforms import ToTensor, ToPILImage, Resize, CenterCrop
from torchvision.utils import make_grid
from sds_2d.utils.misc import step_check, seed_everything
from sds_2d.utils.stable_diffusion import decode_latents

from infedit.pipeline_infedit import InfEditPipeline, LCMScheduler

seed_everything(42)

device = torch.device(os.getenv("INFEDIT_DEVICE", "cuda"))

# Experimental: schedule reweighting
beta_start = 0.00085
beta_end = 0.012

num_train_timesteps = 1000


portion_before = 0.0
portion_after = 0.0

portion_before_idx = int(num_train_timesteps * portion_before)
portion_after_idx = int(num_train_timesteps * portion_after)

beta_m = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=torch.float32)[portion_before_idx]

reweighted_betas = torch.cat([
    torch.linspace(beta_start**0.5, beta_m, portion_after_idx, dtype=torch.float32) ** 2,
    torch.linspace(beta_m, beta_end**0.5, num_train_timesteps - portion_after_idx, dtype=torch.float32) ** 2
])

scheduler = LCMScheduler.from_config("SimianLuo/LCM_Dreamshaper_v7", subfolder="scheduler", trained_betas=reweighted_betas)

pipe_kwargs = {
    "safety_checker": None,
    "feature_extractor": None,
    "requires_safety_checker": False,
    "torch_dtype": torch.float16,
    "cache_dir": ".cache",
}

# pipe = InfEditPipeline.from_pretrained("stabilityai/stable-diffusion-2-1-base")
pipe = InfEditPipeline.from_pretrained("SimianLuo/LCM_Dreamshaper_v7", **pipe_kwargs)
pipe.scheduler = scheduler

# pipe = InfEditPipeline.from_pretrained("Lykon/dreamshaper-7", **pipe_kwargs)
# pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
# pipe.fuse_lora()

pipe = pipe.to(device)

pipe.safety_checker = None

# torch.set_default_device(device)

# src_img = load_image("../imgs/corgi.png")

# src_img = load_image("../imgs/face0.png")
# src_img = load_image("../imgs/face2.png")

max_num_imgs = 8  # 8

src_imgs = []
for i, p in enumerate(sorted(
        list(Path("../imgs").glob("view*.png")), key=lambda x: int(x.stem.split("view")[1])
)):
    if i >= max_num_imgs:
        break
    src_imgs.append(load_image(str(p)))

masks = []
for i, p in enumerate(sorted(
        list(Path("../imgs/a_person_mask_64_view/").glob("*.png")), key=lambda x: int(x.stem) if "viz" not in str(x.stem) else 999999
)):
    if i >= max_num_imgs:
        break
    masks.append(load_image(str(p)))

# for i, p in enumerate(
#         # list(Path("../imgs").glob("view*.png")), key=lambda x: int(x.stem.split("view")[1])
#     list(Path("../imgs/bear").glob("frame_*.jpg"))
# ):
#     if i >= max_num_imgs:
#         break
#     src_imgs.append(load_image(str(p)))


# src_imgs = [
#     load_image("../imgs/view13.png"),
#     load_image("../imgs/view14.png"),
#     load_image("../imgs/view15.png"),
#     load_image("../imgs/view16.png"),
#     load_image("../imgs/view17.png"),
#     load_image("../imgs/view18.png"),
#     load_image("../imgs/view19.png"),
#     load_image("../imgs/view20.png"),
# ]
#
# masks = [
#     load_image("../imgs/a_person_mask_64_view/0013.png"),
#     load_image("../imgs/a_person_mask_64_view/0014.png"),
#     load_image("../imgs/a_person_mask_64_view/0015.png"),
#     load_image("../imgs/a_person_mask_64_view/0016.png"),
#     load_image("../imgs/a_person_mask_64_view/0017.png"),
#     load_image("../imgs/a_person_mask_64_view/0018.png"),
#     load_image("../imgs/a_person_mask_64_view/0019.png"),
#     load_image("../imgs/a_person_mask_64_view/0020.png"),
# ]


# src_imgs = [
#     load_image("../imgs/bear/0001.png"),
#     load_image("../imgs/bear/0018.png"),
#     load_image("../imgs/bear/0034.png"),
#     load_image("../imgs/bear/0081.png"),
# ]
#
# masks = [
#     load_image("../imgs/bear_mask_96_view/0001.png"),
#     load_image("../imgs/bear_mask_96_view/0018.png"),
#     load_image("../imgs/bear_mask_96_view/0034.png"),
#     load_image("../imgs/bear_mask_96_view/0081.png"),
# ]

# src_imgs = [
#     load_image("../tmp/view_st_0.png"),
#     load_image("../tmp/view_st_1.png"),
#     load_image("../tmp/view_st_2.png"),
#     load_image("../tmp/view_st_3.png"),
# ]

# src_imgs = [
#     load_image("../imgs/deg30_v0.png"),
#     load_image("../imgs/deg30_v1.png"),
#     load_image("../imgs/deg30_v2.png"),
#     load_image("../imgs/deg30_v3.png"),
# ]

# src_imgs = [
#     load_image("../imgs/corgi.png"),
#     load_image("../imgs/corgi.png"),
#     load_image("../imgs/corgi.png"),
#     load_image("../imgs/corgi.png")
# ]

print(f"len(src_imgs): {len(src_imgs)}")

rec_pred_x0 = []

num_inference_steps = 20
log_interval = num_inference_steps // 5

self_q_edit_step_thresh = 0.0 #0.7
self_kv_edit_step_thresh = 0 # self_q_edit_step_thresh  # higher for less editing, lower for more editing
cross_edit_step_thresh = 0.7  # FIXME

attn_masking = False
attn_masking_temperature = 0.0

strength = 1.0

context_size = 4  # FIXME

torch.autograd.set_detect_anomaly(True)

# source_prompt = "a stone bear"
# prompt = "a polar bear"
# prompt = "a shiny bear statue made of pure gold"

# prompt = "a polar bear"

source_prompt = "a man"
prompt = "a Spiderman"
# prompt = "a Spiderman in a red mask"


# source_prompt="a yellow corgi"
# prompt = "a blue corgi"

mask_inpainting = False

def record_intermediate_latents_callback(i, t, pred_x0_all_views):
    if step_check(i, log_interval, run_at_zero=True):
        print(f"log at step {i}/{num_inference_steps}")
        rec_pred_x0.append(pred_x0_all_views.detach().clone())
    return dict()


kwargs = dict(
    source_prompt=source_prompt,
    prompt=prompt,
    positive_prompt="",
    negative_prompt="dark, blurry, foggy, low resolution, defects, oversaturate, unnatural",
    prompt_highlight="",
    source_prompt_highlight="",
    self_kv_edit_step_thresh=self_kv_edit_step_thresh,  # higher, the LESS step it will be applied  (apply at later stage)
    self_q_edit_step_thresh=self_q_edit_step_thresh,  # higher, the MORE steps it will be applied  (apply at earlier stage)
    cross_edit_step_thresh=cross_edit_step_thresh,  # higher, the MORE steps it will be applied  (apply at earlier stage)
    thresh_src=0.3,  # for local blend
    thresh_tgt=0.3,
    enable_attn_control=True,
    enable_local_blend=False,
    image=src_imgs,
    num_inference_steps=num_inference_steps,
    # num_images_per_prompt=len(src_imgs),
    eta=1.,
    strength=strength,
    guidance_scale=2.0,  # 3.5,  # tgt
    source_guidance_scale=1.0,  # 2.5,
    denoise_model=True,
    output_type="pt",
    callback_on_step_end=record_intermediate_latents_callback,
    callback_on_step_end_tensor_inputs=["pred_x0_all_views"],
    context_size=context_size,
    context_stride=1,
    context_overlap=0,  # 1,
    attn_mode=0,  # 0: KEYFRAME, 1: CONTEXT, 2: DISABLED
    masks=masks,
    mask_inpainting=mask_inpainting,
    attn_masking=attn_masking,
    attn_masking_temperature=attn_masking_temperature,
    use_lcm_guidance=False,
    ddcm_until=1.0
)

note = f"kv-mismatch,ddcm_until={kwargs['ddcm_until']},strength={strength},steps={num_inference_steps},kv{self_kv_edit_step_thresh}, q{self_q_edit_step_thresh}"


timestr = time.strftime("%Y%m%d-%H%M%S")
folder = Path(f"../tmp_test_sp/@{timestr}|{note}|{prompt}")
folder.mkdir(parents=True, exist_ok=True)

print(f"folder: {folder}")


images = pipe(
    **kwargs
).images


def batch_decode(latents: List[torch.Tensor], vae):
    for latent in latents:
        yield decode_latents(latent, vae).detach().cpu()


# # TODO: since rec_pred_x0 is too long, we keep the last
# rec_pred_x0 = rec_pred_x0[-1:]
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

ToPILImage()(img).save(folder / f"result.png")

with open(folder / "kwargs.txt", "w") as f:
    f.write(str(kwargs))

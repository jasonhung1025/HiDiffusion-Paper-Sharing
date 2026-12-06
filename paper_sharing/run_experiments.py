"""One method per process. Completed images and records are resumable."""
import argparse
import os
import random
import time
import numpy as np
import torch
from diffusers import DiffusionPipeline, DDIMScheduler
from hidiffusion import apply_hidiffusion
from config import SETTINGS as C, METHODS, OUT, FINGERPRINT, jobs, image_path, record_path, complete, setup_output, atomic_json

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.Generator(device='cuda').manual_seed(seed)

def build_pipeline(method):
    scheduler = DDIMScheduler.from_pretrained(C['model_id'], subfolder='scheduler')
    pipe = DiffusionPipeline.from_pretrained(C['model_id'], scheduler=scheduler,
        torch_dtype=torch.float16, variant='fp16', use_safetensors=True).to('cuda')
    if method != 'baseline':
        apply_hidiffusion(pipe, apply_raunet=True, apply_window_attn=(method == 'hidiffusion'))
    pipe.set_progress_bar_config(disable=True)
    return pipe

def generate(pipe, prompt, seed):
    generator = seed_all(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(prompt=prompt, negative_prompt=C['negative_prompt'],
                      height=C['height'], width=C['width'], num_inference_steps=C['steps'],
                      guidance_scale=C['guidance_scale'], eta=C['eta'], generator=generator,
                      num_images_per_prompt=1)
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    # The original SD safety checker stays enabled identically for all methods.
    flags = getattr(result, 'nsfw_content_detected', None)
    flagged = bool(flags[0]) if flags is not None else None
    return result.images[0], latency, flagged

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=METHODS)
    ap.add_argument('--seeds', type=int, nargs='+', choices=C['seeds'], default=C['seeds'])
    a = ap.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        ap.error('Duplicate seeds')
    setup_output()
    pending = [j for j in jobs(a.method) if j['seed'] in a.seeds and not complete(j)]
    print(f'{a.method}: {len(pending)} remaining', flush=True)
    if not pending: return
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for generation')
    gpu = torch.cuda.get_device_name(0)
    seed_all(C['warmup_seed'])
    pipe = build_pipeline(a.method)
    # Full 50-step warm-up on the same pipeline. Upstream resets its RAU counters
    # at the end of the scheduler's full denoising loop. Not included in CSV.
    print('Warm-up (not recorded)', flush=True)
    generate(pipe, pending[0]['prompt'], C['warmup_seed'])
    for i,j in enumerate(pending, 1):
        im, latency, flagged = generate(pipe, j['prompt'], j['seed'])
        p = image_path(j)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp.png')
        im.save(tmp, format='PNG')
        tmp.replace(p)
        atomic_json(record_path(j), dict(j, fingerprint=FINGERPRINT, latency_sec=latency,
            safety_flagged=flagged, gpu=gpu, gpu_selector=os.environ.get('CUDA_VISIBLE_DEVICES', ''), image=str(p.relative_to(OUT))))
        print(f'[{i}/{len(pending)}] {j["id"]}: {latency:.3f}s; safety_flagged={flagged}', flush=True)

if __name__ == '__main__': main()

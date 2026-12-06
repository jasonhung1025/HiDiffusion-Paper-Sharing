"""Fixed experiment definition; no changes to upstream HiDiffusion."""
import json
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'outputs' / 'paper_sharing'
METHODS = {'baseline': 'Original SD', 'raunet': 'RAU-Net Only', 'hidiffusion': 'Full HiDiffusion'}
CONDITIONS = ('local', 'long_range')
SETTINGS = dict(model_id='stable-diffusion-v1-5/stable-diffusion-v1-5',
    clip_model='openai/clip-vit-large-patch14', width=1024, height=1024,
    steps=50, guidance_scale=7.5, eta=1.0, precision='fp16',
    scheduler='DDIM', seeds=[1,2,3], batch_size=1,
    prompt_version='v3', generation_protocol='seed-sharded multi-GPU; each seed assigned to one GPU for all methods',
    negative_prompt='blurry, low quality, distorted, black and white, monochrome, grayscale, watermark, text', warmup_seed=999,
    upstream_commit='e9ec39a58805c3c44c650e2e745c0aa600824f0e',
    clip_definition='cosine similarity of normalized CLIP image and positive prompt embeddings (no scaling)',
    latency_definition='wall-clock synchronized pipeline call including text encoding, denoising, VAE decoding and safety check; excludes load and save')
PROMPTS = json.loads((HERE / 'prompts.json').read_text())
SPEC = dict(settings=SETTINGS, prompts=PROMPTS, methods=METHODS)
FINGERPRINT = hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode()).hexdigest()

def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    tmp.replace(path)

def setup_output():
    p = OUT / 'experiment_settings.json'
    if p.exists():
        if json.loads(p.read_text()) != SPEC:
            raise RuntimeError('Existing output uses different settings. Move outputs/paper_sharing aside before changing settings.')
    else:
        atomic_json(p, SPEC)

def jobs(method=None):
    for m in ([method] if method else METHODS):
        for p in PROMPTS:
            for seed in SETTINGS['seeds']:
                yield dict(method=m, scene=p['scene'], condition=p['condition'], prompt=p['prompt'], seed=seed,
                           id=f"{p['scene']}_{p['condition']}_s{seed}_{m}")

def image_path(j):
    return OUT / 'images' / j['method'] / j['scene'] / j['condition'] / f"seed_{j['seed']}.png"

def record_path(j):
    return OUT / 'records' / (j['id']+'.json')

def complete(j):
    from PIL import Image
    try:
        r = json.loads(record_path(j).read_text())
        if r['fingerprint'] != FINGERPRINT or any(r[k] != v for k,v in j.items()):
            return False
        with Image.open(image_path(j)) as im:
            if im.size != (SETTINGS['width'], SETTINGS['height']): return False
            im.verify()
        return True
    except (OSError, ValueError, KeyError):
        return False

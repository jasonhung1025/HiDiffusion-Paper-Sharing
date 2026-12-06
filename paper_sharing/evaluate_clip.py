"""Score each image against its original positive prompt, using one fixed CLIP."""
import argparse
import json
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from config import SETTINGS as C, OUT, jobs, complete, image_path, atomic_json, FINGERPRINT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda', choices=['cuda','cpu'])
    a = ap.parse_args()
    all_jobs = list(jobs())
    missing = [j['id'] for j in all_jobs if not complete(j)]
    if missing: raise RuntimeError(f'Incomplete generation: {missing}')
    model = CLIPModel.from_pretrained(C['clip_model']).eval().to(a.device)
    processor = CLIPProcessor.from_pretrained(C['clip_model'])
    text_cache = {}
    with torch.inference_mode():
        for i,j in enumerate(all_jobs, 1):
            prompt = j['prompt']
            if prompt not in text_cache:
                tokens = processor(text=[prompt], return_tensors='pt', padding=True, truncation=False)
                if tokens['input_ids'].shape[1] > model.config.text_config.max_position_embeddings:
                    raise ValueError(f'CLIP prompt too long: {prompt}')
                text_cache[prompt] = F.normalize(model.get_text_features(**{k:v.to(a.device) for k,v in tokens.items()}).float(), dim=-1)
            with Image.open(image_path(j)) as im:
                pixels = processor(images=im.convert('RGB'), return_tensors='pt')['pixel_values'].to(a.device)
            image_features = F.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1)
            score = float((image_features * text_cache[prompt]).sum().cpu())
            atomic_json(OUT / 'clip_records' / (j['id']+'.json'), dict(id=j['id'], fingerprint=FINGERPRINT,
                clip_model=C['clip_model'], clip_score=score))
            print(f'[{i}/{len(all_jobs)}] {j["id"]}: CLIP={score:.6f}', flush=True)

if __name__ == '__main__': main()

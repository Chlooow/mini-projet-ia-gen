"""Effet de la graine, du nombre d'étapes et de la force sur l'inpainting (GPU requis)."""
import json, time

import torch
from PIL import Image, ImageDraw

from lab import DEV, RUN, composite, read

MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
PROMPT = "large broken glass, missing shard on a bottle rim, top view macro photo"
BASE = dict(seed=0, steps=30, strength=1.0)
VARIATIONS = dict(seed=[0, 1, 2], steps=[10, 30, 50], strength=[0.6, 0.8, 1.0])

def load(path, mode):
    # split.csv écrit sous Windows : les antislashs cassent les chemins sous Linux (Colab).
    return Image.open(path.replace("\\", "/")).convert(mode)

def run(pipe):
    rows = read("train")
    good = next(r for r in rows if r["label"] == "0")
    bad = next(r for r in rows if r["type"] == "broken_large")
    img = load(good["path"], "RGB")
    mask = load(bad["mask"], "L").resize(img.size)
    x0, y0, x1, y1 = mask.getbbox()
    s = min(max(x1 - x0, y1 - y0) * 2, *img.size)
    x = int(min(max((x0 + x1 - s) / 2, 0), img.width - s))
    y = int(min(max((y0 + y1 - s) / 2, 0), img.height - s))
    box = (x, y, x + s, y + s)

    grid = Image.new("RGB", (3 * 320, 3 * 340), "white")
    draw, seconds = ImageDraw.Draw(grid), {}
    for row, (name, values) in enumerate(VARIATIONS.items()):
        for col, value in enumerate(values):
            p = {**BASE, name: value}
            start = time.time()
            res = pipe(prompt=PROMPT, image=img.crop(box).resize((512, 512)),
                       mask_image=mask.crop(box).resize((512, 512)),
                       num_inference_steps=p["steps"], strength=p["strength"],
                       generator=torch.Generator(DEV).manual_seed(p["seed"])).images[0]
            seconds[f"{name}={value}"] = round(time.time() - start, 2)
            out = composite(img, res, box, mask).crop(box).resize((320, 320))
            grid.paste(out, (col * 320, row * 340 + 20))
            draw.text((col * 320 + 5, row * 340 + 5), f"{name}={value}", fill="black")
    grid.save(RUN / "study.png")
    gpu = torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"
    (RUN / "study.json").write_text(json.dumps(dict(base=BASE, seconds=seconds, device=gpu), indent=2))


if __name__ == "__main__":
    from diffusers import StableDiffusionInpaintPipeline

    assert DEV == "cuda", "La diffusion demande un GPU (ex. Google Colab, runtime T4)."
    run(StableDiffusionInpaintPipeline.from_pretrained(MODEL, torch_dtype=torch.float16).to(DEV))
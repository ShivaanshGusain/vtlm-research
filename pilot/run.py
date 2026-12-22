"""End-to-end frozen-checkpoint pilot on the GX10."""
import argparse
import json
import platform
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

from .analysis import TIMED, summarize
from .data import digest, image_name, validate

MODEL = "llava-hf/llava-1.5-7b-hf"
PROMPT = "USER: <image>\n{question}\nAnswer yes or no.\nASSISTANT:"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def choices_for(tokenizer, prompt):
    original = tokenizer(prompt, add_special_tokens=False).input_ids
    result = []
    for answer in (" Yes", " No"):
        ids = tokenizer(prompt+answer, add_special_tokens=False).input_ids
        if ids[:-1] != original:
            raise ValueError(f"Expected a single contextual continuation for {answer!r}")
        result.append(ids[-1])
    if result[0] == result[1]:
        raise ValueError("Cannot distinguish yes and no")
    return result


def run(args):
    import torch
    import transformers
    from PIL import Image
    from huggingface_hub import model_info
    if transformers.__version__ != "4.55.4":
        raise RuntimeError("Pinned Llama layer interface requires transformers 4.55.4")
    if not torch.cuda.is_available() or "nv25.08" not in torch.__version__:
        raise RuntimeError("Expected GX10 CUDA with the NVIDIA 25.08 torch build. Check uv import paths.")
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    from .model import Pilot, Ridge

    out = args.output
    data = json.loads(args.manifest.read_text())
    validate(data)
    sizes = tuple(len(data[k]) for k in ("calibration", "replay", "evaluation"))
    if sizes != ((2, 1, 2) if data["smoke"] else (64, 4, 1000)):
        raise ValueError("Unexpected split sizes")
    for key in ("calibration", "replay", "evaluation"):
        for pair in data[key]:
            for item in pair:
                path = args.manifest.parent/"val2014"/image_name(item)
                if digest(path) != item["sha256"]:
                    raise ValueError(f"Image changed: {path}")

    torch.manual_seed(1729)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    # Pin both processor and weights to the same immutable snapshot.
    revision = args.revision or model_info(MODEL).sha
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Pass a 40-character repository commit for --revision")
    meta = dict(model=MODEL, revision=revision, python=sys.version, machine=platform.machine(),
                torch=str(torch.__version__), torch_path=torch.__file__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                transformers=transformers.__version__, precision=args.precision, prompt=PROMPT,
                manifest_hash=digest(args.manifest), seed=1729, attention="eager")
    save(out/"environment.json", meta)
    processor = AutoProcessor.from_pretrained(MODEL, revision=revision, use_fast=False)
    # One GPU. Keep the vendor torch and avoid an Accelerate dependency.
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL, revision=revision, torch_dtype=dtype, attn_implementation="eager",
        use_safetensors=True).to("cuda:0")
    engine = Pilot(model)
    processor.patch_size = model.config.vision_config.patch_size
    processor.vision_feature_select_strategy = "default"
    processor.num_additional_image_tokens = 1
    cfg = engine.lm.config
    if (len(engine.all), engine.slots, model.config.vision_feature_layer,
        cfg.model_type, cfg._attn_implementation, cfg.num_key_value_heads,
        engine.blocks[0].self_attn.head_dim) != (32, 576, -2, "llama", "eager", 32, 128):
        raise RuntimeError("Unexpected model geometry or backend")
    per = 2*engine.slots*cfg.num_key_value_heads*engine.blocks[0].self_attn.head_dim*model.lm_head.weight.element_size()
    meta.update(slot_count=engine.slots, selected_layers=sorted(engine.selected),
                visual_bytes_all=per*len(engine.all), visual_bytes_selected=per*len(engine.selected))
    save(out/"environment.json", meta)

    def image(row):
        with Image.open(args.manifest.parent/"val2014"/image_name(row)) as f:
            return f.convert("RGB")

    def inputs(pic, prompt):
        batch = processor(text=prompt, images=pic, return_tensors="pt")
        return batch.input_ids.to(engine.device), batch.pixel_values.to(engine.device, dtype)

    def stream(group):
        for pair in data[group]:
            yield from pair

    def predict(logits, choices):
        values = logits[choices].float()
        margin = (values[0]-values[1]).item()
        return dict(answer="yes" if margin >= 0 else "no", margin=margin,
                    greedy_id=logits.argmax().item())

    def timed(arm, pic, prompt):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        then = time.perf_counter()
        ids, pixels = inputs(pic, prompt)
        if arm == "native":
            logits = engine.native(ids, pixels, True)[0]
        else:
            logits = engine.static_run(ids, pixels, arm)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-then)*1000
        return logits, ms, torch.cuda.max_memory_allocated()/2**20

    with torch.inference_mode():
        print("G0: checking replay", flush=True)
        leading = None
        with (out/"replay.jsonl").open("w") as f:
            for item in stream("replay"):
                prompt = PROMPT.format(question=item["question"])
                ids, pixels = inputs(image(item), prompt)
                choices = choices_for(processor.tokenizer, prompt)
                start, _ = engine.bounds(ids)
                if leading is not None and not torch.equal(ids[:, :start], leading):
                    raise RuntimeError("Variable leading prefix in replay")
                leading = ids[:, :start].clone()
                report = engine.replay(ids, pixels, choices)
                print(json.dumps(dict(image_id=item["image_id"], **report), allow_nan=False), file=f, flush=True)
        save(out/"gate0.json", dict(passed=True))
        if args.replay_only:
            return

        print("Calibrating V only on disjoint images", flush=True)
        seed = torch.Generator().manual_seed(1729)
        stats = Ridge()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        then = time.perf_counter()
        for item in stream("calibration"):
            ids, pixels = inputs(image(item), PROMPT.format(question=""))
            start, _ = engine.bounds(ids)
            if not torch.equal(ids[:, :start], leading):
                raise RuntimeError("Variable leading prefix")
            rows = torch.randperm(engine.slots, generator=seed)[:64].to(engine.device)
            stats.add(*engine.training_rows(ids, pixels, rows))
        engine.ridge, penalty = stats.solve(dtype)
        torch.cuda.synchronize()
        save(out/"fit.json", dict(seconds=time.perf_counter()-then, rows=stats.n, penalty=penalty,
                                  peak_mib=torch.cuda.max_memory_allocated()/2**20))
        del stats
        if args.save_maps:
            torch.save(engine.ridge, out/"values.pt")

        print("Warming up, then interleaving all conditions", flush=True)
        warm = next(stream("replay"))
        pic, prompt = image(warm), PROMPT.format(question=warm["question"])
        for _ in range(1 if data["smoke"] else 3):
            for arm in TIMED:
                timed(arm, pic, prompt)
        rng = random.Random(1729)
        results = []
        with (out/"predictions.jsonl").open("w") as f:
            for number, item in enumerate(stream("evaluation"), 1):
                pic, prompt = image(item), PROMPT.format(question=item["question"])
                choices = choices_for(processor.tokenizer, prompt)
                order = list(TIMED)
                rng.shuffle(order)
                arms = {}
                for arm in order:
                    logits, ms, peak = timed(arm, pic, prompt)
                    arms[arm] = dict(**predict(logits, choices), ms=ms, peak_mib=peak)
                ids, pixels = inputs(pic, prompt)
                start, _ = engine.bounds(ids)
                if not torch.equal(ids[:, :start], leading):
                    raise RuntimeError("Variable leading prefix")
                arms["blind"] = predict(engine.static_run(ids, pixels, "blind"), choices)
                for arm, logits in engine.diagnostics(ids, pixels):
                    arms[arm] = predict(logits, choices)
                record = dict(**item, arms=arms, timed_order=order, answer_token_ids=choices)
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
                results.append(record)
                if number % 20 == 0:
                    print(f"Evaluated {number} images", flush=True)
        report = summarize(results, data)
        save(out/"summary.json", report)
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="Fresh directory for this run")
    parser.add_argument("--revision", help="Immutable HF SHA, required for offline use")
    parser.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--save-maps", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, args.output/"manifest.json")
    source = Path(__file__).parent
    shutil.copytree(source, args.output/"source", ignore=shutil.ignore_patterns("__pycache__"))
    save(args.output/"arguments.json", {k: str(v) for k, v in vars(args).items()})
    try:
        run(args)
    except Exception:
        (args.output/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

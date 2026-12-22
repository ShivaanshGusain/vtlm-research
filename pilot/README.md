# First measured-gap pilot · GX10 pod only

No local execution is required. Copy the VTLM directory including pilot/ and tests/ to the GX10. Keep the existing NVIDIA PyTorch 25.08-py3 container. Run from VTLM with its original system Python available and no other virtual environment activated. See [protocol and interpretation](PROTOCOL.md) before looking at results.

## Downloads

| Resource | Needed for | Acquisition |
|---|---|---|
| [uv](https://docs.astral.sh/uv/getting-started/installation/) for Linux aarch64 | Environment setup | Only if missing. The standalone installer below is optional. |
| [Pinned add-ons](requirements-gx10.txt) | Model, image processor and tokenizer | The setup step uses uv in an isolated directory with access to system packages. |
| [LLaVA-1.5-7B HF](https://huggingface.co/llava-hf/llava-1.5-7b-hf/tree/main) | Full model, tokenizer, CLIP vision tower, projector and Vicuna decoder | Roughly 14.1 GB. First smoke run downloads the repository's required files to the HF cache. The pilot reuses the same revision. |
| [VQAv2 validation](https://visualqa.org/download) | Questions, human answers and complementary pair IDs | Three ZIPs below, automatically fetched. Leave compressed. |
| [COCO val2014](https://cocodataset.org/#download) | RGB images | Only the selected 10 images for smoke, 2,136 total including those 10 for the full pilot. Optional complete validation archive about 6 GB. |

Allow about 25 GB of free persistent disk for the selected-image route or 35 GB with archive and cache headroom. These are planning estimates. The pod needs outbound HTTPS to PyPI, Hugging Face including file storage hosts and Amazon S3, unless already staged. No separate Llama, CLIP, ViCA model, training split, COCO annotations, custom CUDA extension or experiment tracker is required.

## Commands for the pod

Only if uv is absent, install it in the pod per the [official instructions](https://docs.astral.sh/uv/getting-started/installation/). For example:

~~~bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
~~~

Set the first path to a persistent, writable volume on your pod. Run each step only after the previous one succeeds.

~~~bash
export VTLM_HOME=/workspace/vtlm-artifacts
bash pilot/gx10.sh setup
bash pilot/gx10.sh smoke
bash pilot/gx10.sh pilot
~~~

1. **setup** validates the container before installing any project add-ons. It uses uv with the pod's own interpreter and system site packages, explicit wheels and dependency resolution disabled. This avoids replacing vendor torch. It runs preflight, data/scoring tests and a tiny random-weight LLaVA GPU test offline. No real weights or dataset are needed here.
2. **smoke** downloads the VQA archives, selected images and model. It checks native versus cloned visual cache replay, fits a tiny values-only map, checks all nine conditions and generates a report marked “smoke only”. Its test images are confined to the full pilot's calibration pool. Stop on errors.
3. **pilot** reuses the smoke checkpoint SHA, prepares the full manifest, enforces its own replay gate, fits on 128 separate images and compares 2,000 evaluation images in 1,000 complementary pairs (Amendment 1 in the protocol). Expect a longer run than the smoke test, roughly a few hours. Eight more images are reserved for replay. All primary claims concern this paired yes/no diagnostic. The benchmark is deliberately smaller than the full open-ended VQA task.

The setup assumes the base container already supplies torch, torchvision, NumPy, typing-extensions, requests and their runtime dependencies. If the check fails, inspect the actual import error and paths before changing the image. Avoid a generic project sync that might replace the NVIDIA packages. The environment chosen here is separate from the initial uv scaffold. See [GX10 constraints](../environment/GX10.md). Source interfaces used are [Transformers 4.55.4 LLaVA](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/llava/modeling_llava.py) and [Llama](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/llama/modeling_llama.py).

## Data and recovery

If automatic download fails, use these official files under $VTLM_HOME/data/:

- [v2_Questions_Val_mscoco.zip](https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip)
- [v2_Annotations_Val_mscoco.zip](https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip)
- [v2_Complementary_Pairs_Val_mscoco.zip](https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Complementary_Pairs_Val_mscoco.zip)

For COCO, place extracted JPEGs in data/val2014/ and use IMAGES=local, or put val2014.zip in data/ and use IMAGES=archive. The archive mode also attempts to fetch the full zip if missing. Only the selected images are extracted. For example:

~~~bash
IMAGES=archive bash pilot/gx10.sh smoke
IMAGES=archive bash pilot/gx10.sh pilot
~~~

Existing output directories are protected. For a new attempt set a fresh RUN_ID. To run a pilot with a renamed smoke directory, set SMOKE_ID to that smoke run's folder name. For offline mode set HF_HUB_OFFLINE=1 and MODEL_SHA to a cached 40-character HF commit for smoke. Use PRECISION=fp32 with a fresh output directory for diagnosis of BF16 replay failures. Keep diagnostic runs distinct from primary results.

## Evidence to bring back

Open $VTLM_HOME/runs/pilot-bf16/summary.json first. It records condition scores, latency, paired gaps, confidence intervals and the predeclared decision. Also retain environment.json, arguments.json, manifest.json, replay.jsonl, gate0.json, fit.json, predictions.jsonl and the source snapshot. A failed run can have failure.txt instead. Setup errors appear directly in the terminal. The result ledger is stored on the pod. To reconstruct a summary there:

~~~bash
"$VTLM_HOME/venv-25.08/bin/python" -m pilot.analysis "$VTLM_HOME/runs/pilot-bf16"
~~~

The primary comparisons are native minus static and ridge minus static. The eight-layer arms are diagnostic adaptations of the ViCA ablation. There is no trained ViCA checkpoint involved. Timings include image preprocessing and first logits. CUDA allocated peaks include resident weights and fitted maps across all conditions, so they are process diagnostics, not standalone deployment memory measurements. The maps are reproducible from the manifest and recorded fit settings. They are not written by default.

# First measured gap · protocol 1

Written before observing model outcomes. This is an exploratory pilot, separate from V2's 64-slot paired-loss hypothesis. No training of decoder, encoder or projector. One checkpoint, llava-hf/llava-1.5-7b-hf, frozen. Its language decoder is already multimodal. No conclusions about a separately pretrained Llama 3 follow.

## Design

Use [VQA v2 validation complementary pairs](https://visualqa.org/download) with the identical question, different COCO images and opposite yes/no answers with ≥8 of 10 votes each. Select deterministically with seed 1729 and no repeated images. Set aside 128 images for fitting, 8 for replay and 1,000 pairs (2,000 images) for evaluation. Use only image pixels and fixed prefix in fitting. This deliberately small diagnostic uses disjoint portions of val2014. Reserve different data for confirmation. Do not call this the official VQA score. A smoke run is for debugging only.

Input is USER, image, question, a short yes/no instruction and ASSISTANT using the checkpoint's [prompt convention](https://huggingface.co/llava-hf/llava-1.5-7b-hf). Choose the higher raw next-token logit for the contextual continuations “ Yes” and “ No”. Verify both are single tokens in context. Save margins and unrestricted greedy first-token IDs. Each image is scored independently. A question-only deterministic model cannot solve a pair.

## G0 · Stop on a replay failure

For each replay image gather cached prefix and visual K/V from native full prefill. Clone the leading and visual pieces into a fresh per-layer cache, discard the suffix and independently replay the question. Verify leading-only prefill and layer-zero static K/V against native entries. Compare native and replay full-vocabulary logits at the answer boundary and after two successive identical greedy continuations. Require identical unrestricted argmax at each point and identical constrained answer at the boundary. Require relative L2 error ≤0.01 in BF16 or ≤0.0001 in FP32 at each checked tensor. Record maximum absolute differences. Re-run with FP32 for diagnosis if BF16 fails, without silently relaxing criteria. Tiny CPU model tests exercise implementation invariants independently. This gate tests a sample, not bitwise equivalence on every input.

## G1 · Measure the gap

Use the same frozen image features, all 576 patch positions and original decoder position IDs. See [ViCA, Tables 1 and 8](https://arxiv.org/html/2602.07574v1). These are specific interventions, not a reproduction of the trained ViCA model or its numbers.

| Name | Decoder operation |
|---|---|
| native | Unmodified LLaVA prefill |
| blind | Remove visual K/V everywhere but preserve text positions |
| native8 | Build native prefix and allow question tokens to read visual memory only in layers 0,1,7,8,9,10,11,14 (zero-based). No speed claim. |
| static | At each layer independently apply its own input RMSNorm and K,V projections to the unchanged multimodal projector output. Rotate K once. No visual residual updates. |
| static8 | Same static rule at the eight layers only. Other layers physically omit visual K/V while retaining prefix text. |

Primary gap = native minus static on strict pair accuracy in percentage points. Secondary contrasts = native minus native8, native minus static8, static minus static8, native8 minus static8. The primary isolates visual updates at full depth. The selected set is a hypothesis about this checkpoint.

## G2 · Can values recover the loss?

Fit layer-specific V from penultimate CLIP patch features to native stored V on 64 uniformly sampled patches per calibration image, same sample for every layer. One shared centered input Gram and separate output blocks for all heads. Use an unpenalized intercept and solve (XᵀX + λI)B = XᵀY with centered X,Y and λ = 0.001 × mean diagonal of XᵀX. No test-time reference cache. Hold static K fixed. Keep exact layer zero because its visual inputs already match. Evaluate ridge and ridge8 against their corresponding static counterparts. This is full-grid KV regression, not conditional response regression. It does not claim to test all linear estimators.

Diagnostic substitutions trueV (static keys, native values) and trueK (native keys, static values) use reference computation and cannot support speed claims. Their interactions can be nonlinear. All arms run for a complete pilot even if the gap is small. No model selection on held-out scores.

## Locked interpretation

- Score a pair as one only if both predictions are correct. Report individual accuracy too. Use 10,000 paired bootstrap resamples of whole pairs and 95% percentile intervals. Report each contrast, discordance counts and uncertainty. Template dependence, calibration subset sensitivity and multiple secondary comparisons limit generalization.
- Require lower endpoint of native minus blind > 0 and native individual accuracy ≥60%. Otherwise investigate the reference, prompt or data.
- For the primary gap require ≥5 points loss and a positive lower endpoint to call it actionable. If the upper endpoint is <5, deprioritize this intervention. Otherwise enlarge the pilot on independent data before concluding.
- For an actionable gap, progress to replication when ridge minus static has positive lower endpoint, ≥2 points observed recovery and recovers ≥30% of the observed gap. Upper endpoint below 1 point means stop this particular V-only recipe. Otherwise mark inconclusive. Compute recovered fraction only for actionable gaps. Keep secondary eight-layer results exploratory.
- If trueV helps and ridge fails, inspect value predictability. If trueK helps more, investigate keys next. If neither helps, inspect interactions. No single failure proves linear transfer impossible.
- Record synchronized, batch-one image-to-first-logits times including preprocessing, vision, prefix, projection, cache and question for deployable arms. Exclude disk I/O, checkpoint loading and evaluation. Interleave order per image after warm-up. Report median/p95, PyTorch allocated peak, logical visual payload and fitting time. Native uses stock prefill and alternatives use explicit masks. This is a harness comparison, not optimized throughput or system-wide memory. Confirm speed later against a latency-matched pruned baseline.

These thresholds are proposed pilot decisions, not conference criteria. Smaller effects can still be inconclusive.

**Amendment 1 (recorded before any model outcome).** Evaluation enlarged from 200 to 1,000 pairs, because 200 pairs give roughly ±6-point paired intervals at about 20% disagreement, too wide for the ≥5-point gap and ≥2-point recovery rules. All thresholds, splits for fitting and replay, prompts and arms are unchanged. Ridge moments are now accumulated about a fixed reference mean for FP32 stability (same estimator), and replay logs the native top-two logit margin (same pass criteria). Freeze this protocol and the data manifest with each run. No retrospective threshold changes.

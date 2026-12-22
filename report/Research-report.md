# VTLM research report · 22 December 2026

**Status** · Design and derivation review. The empirical questions remain open. This is a living record of decisions, separate from the [prospective study](../proposal/V2.md). No new test code or model runs were produced during this review.

## What we are trying to establish

A vision transformer processes a complete grid of patches. It computes internal keys and values during attention. A causal language model stores keys and values to reuse earlier context during generation. VTLM asks whether a small learned transformation can turn the former into a useful instance of the latter. The transformation must work on unseen images without first running their full visual sequence through a language decoder.

A strong result would help someone who needs to answer unanticipated questions about many new images. On the first question, a learned cache might reduce decoder prefill. On subsequent questions, both a conventional system and a direct mapper can reuse a cached image. Repeated use therefore justifies a distinct speed claim only if construction or reading is cheaper. The relevant alternative is a good inexpensive projector or token selection method.

The original PDF supplied the hypothesis, and the earlier draft in the parent workspace developed response matching. Neither draft supplies empirical evidence. This revision keeps the original supervised experiment, builds the reference with the very same receiver, and adds position and causal controls. Claims about an already trained multimodal decoder remain separate.

## What changed after the mathematical review

| Earlier assumption or ambiguity | Current decision | Why it matters |
|---|---|---|
| A vision encoder has a ready-to-transfer autoregressive cache. | Extract internal attention projections. Account for the cost of retaining them. | The ViT normally processes all patches at once. |
| Both proposed checkpoints use 2D rotary position. | CLIP and RoPE-ViT are separate branches. | [CLIP](https://github.com/openai/CLIP/blob/main/clip/model.py) adds a learned position table. [RoPE-ViT](https://github.com/naver-ai/rope-vit/blob/main/models/vit_rope.py) operates on patch queries and keys. |
| Undoing rotation removes all position. | Undo exactly one explicit rotation at its native layer and head. | Deep features can still contain spatial information. |
| A linear transformation can convert arbitrary visual phases into 1D. | Require frequency compatibility for an exact shared conversion. Otherwise separate the two coordinate systems explicitly. | [The phase proof](../mathematics/01-position.md) rules out a general identity and leaves statistical prediction open. |
| All switches can use the same pre-rotation target. | In a refit express the stored teacher key in the candidate's own output basis. Keep a frozen-switch comparison separately. | This prevents charging an arm for a rotation we chose to omit. |
| Original ViT projections offer extra information. | Compare matched normalized hidden features and fold affine routes exactly when possible. | Fixed projections can change optimization even with the same representable functions. |
| Caption and patch rows are the only possible regression targets. | Use decoder visual positions from a same-grid reference, or align response rows at any length. | This recovers two legitimate least-squares problems. |
| The response regression is entirely closed form. | Only the shared value map is linear once candidate keys and probe contexts are fixed. | Key optimization changes probabilities. Earlier errors can change later queries. |
| Paired loss automatically demonstrates better grounding. | Separate diagonal weighting, meaningful contrasts and ordinary supervision. | With balanced pairs, the difference mode receives $1+4\gamma$ times the ordinary weight. This is a design choice, not evidence of a gain. |
| Reducing slots proves acceleration. | Record real end-to-end latency and total memory against equal-slot competitors. | Four times fewer positions save cache bytes even in a system that runs slower. |

## Trace one image through the proposed routes

Take a 224-pixel image of a red ball to the left of a blue box. The user later asks which object is on the left. A correct object answer alone is ambiguous evidence. Include the same question with the positions reversed and an irrelevant change such as background color. A spatially useful representation should change its answer for the reversal and keep it correct for the background edit.

1. CLIP produces 256 patch positions. Its own learned locations remain in the features. With C1 a predicted Llama key additionally receives its assigned sequence phase. With C0 it enters the cache directly. In both cases the text query rotates. No-extra-rotation scores can therefore change with the text offset.
2. RoPE-ViT produces 196 patch positions at this resolution. For R1 read the pre-rotation key or undo the exact 2D rotation on each patch before averaging. Then map into target head coordinates, rotate at the declared Llama position and store. R0 omits the final rotation. P1 and P0 deliberately keep the source phase to test whether undoing it matters.
3. The shared mapper never receives the question. A later text query reads visual and text entries in the same softmax. On a compressed grid, reducing the visual probability mass can change the answer even if the visual-only average is unchanged.
4. Compare the change in response between the two images for identical probe queries and identical text memory. Then let the complete decoder produce its own queries and answers. Only the latter establishes task behavior.

One classroom example captures the risk. Two visual entries with identical scores and unit values compete with one zero-valued text entry of the same score. The output is 2/3. Collapse the visual entries to one and it is 1/2. A constant score correction of log 2 is exact for this duplicate group. For different keys it generally is not. This is a derived example, not a new model measurement. The earlier standalone synthetic script remains outside VTLM and is excluded from experiment counts.

## Interpretation guide for future results

| Observation | First competing explanation | Follow-up that would distinguish it |
|---|---|---|
| C0 beats C1 only when compressing | Position spacing changes with the slot budget | Compare fixed text coordinates and contiguous coordinates separately. |
| R1 beats P1 | Rotations cancel when averaging, independent of decoder alignment | Repeat at full grid, then compare inversion before versus after pooling. |
| R1 beats R0 on the first block only | Pre-rotation rows have little layout information initially | Repeat with identical-patch permutations and deep representations. |
| A projected KV fit beats H | Feature scaling or regularization | Reproduce its function by folding and compare a matched effective penalty. |
| Excellent cache error, poor answers | Errors align with decisive queries or accumulate across depth | Use native/predicted key and value substitutions plus late-layer student query replay. |
| More visual attention, unchanged accuracy | The values may lack relevant content | Restore reference values at full length and inspect question families. |
| Better paired score on the development split only | Pair leakage or template adaptation | Confirm on image-disjoint pairs and held-out question families. |
| Faster than full prefill only | Simpler compression might suffice | Compare equally small pooled and pruned baselines with the same reusable prefix policy. |

## Claim and evidence register

| ID | Claim | Current status | Evidence still needed |
|---|---|---|---|
| M1 | Phase inversion and compatibility condition | Derived with fixed orthogonal rotations | Check model-specific channel order and phase convention |
| M2 | Affine equivalence and conditional ridge optimum | Derived with stated constraints | Numerical conditioning, exact hook correspondence and precision |
| M3 | Preserve visual content and mass to preserve a head response | Derived for common query and text memory | Evidence of relevance across real questions and layers |
| H1 | Visual KVs give useful training efficiency | Open | Same-input, same-budget curves and generalized ridge control |
| H2 | Source removal improves spatial behavior | Open | Within-checkpoint factorial study, held-out effects and interaction |
| H3 | Paired response training improves discrimination | Open, primary candidate | Ordinary, diagonal and wrong-pair controls on locked images |
| H4 | Shared mapper lowers practical cost | Open | Measured latency, peak memory and quality with inexpensive competitors |
| N1 | Exact formulation is original | Unresolved | Updated full-method and citation review before submission |
| E1 | GX10 can execute the complete workload on 25.08 | Partially supported by the team's BF16 probe | [Environment checks](../environment/GX10.md) under actual dependencies |

## Planning record and update discipline

**22 December 2026.** The [official IJCAI 2027 call](https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/) lists 4 January for abstracts and 11 January for full papers. That leaves 13 and 20 calendar days. A 29 December evidence review is a planning suggestion. It is not a venue rule. The available evidence today supports an internal proposal only. Preserve the record of AI assistance for any mathematics, analysis or later experimental work incorporated into a submission. Authors should write the initial submission text themselves and follow the call's local labeling and Use of AI requirements.

**Next evidence review.** Begin with a verified teacher and replay. If replay fails, withhold all downstream claims. If grounding fails, the teacher cannot establish preservation of visual evidence. If both pass, use full-grid position interventions before pooling. Lock the primary comparison, data split and study size before viewing held-out outcomes.

For each later update append the date, version, evidence ID, source or run IDs, previous prediction, observed effect and interval, strongest alternate explanation, change to the proposal and next discriminating check. Preserve contradictory observations. Distinguish reported prior work, analytical consequences, diagnostic pilots and locked evaluations. No numerical model results have been entered.

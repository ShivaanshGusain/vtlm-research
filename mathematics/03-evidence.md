# 3 · From local attention to claims about a model

## 3.1 Exact replay and approximate error

Fix the checkpoint, leading prompt, positions, mask, question tokens and evaluation-mode arithmetic. Suppose a cache injection path provides the same layer-wise visual keys and values as normal prefill, with identical nonvisual state. At the first text layer, text inputs agree. The same query sees identical keys and values and produces the same response. All residual and feed-forward operations then agree. Induct over layers, and then over subsequent text tokens with identical history. Logits are identical. The proof also works if attention responses agree exactly for every query actually reached along that trajectory, even with different cache lengths, provided text positions and visibility remain identical. Sampling additionally requires coupled randomness. Finite precision and different attention kernels may introduce round-off. Compare the last prompt token's prediction and several forced continuation logits before using greedy generations.

For an approximate statement stack all text states for a fixed history in $h_l$ at layer l. Denote reference and candidate blocks $F_l$ and $\widehat F_l$. Let $\epsilon_l=\|\widehat F_l(h_l)-F_l(h_l)\|$ measure error at the reference state. Suppose the candidate block has Lipschitz constant $L_l$ on the region between the two inputs, meaning a change in its input changes the output by at most that factor times the input distance. Add and subtract $\widehat F_l(h_l)$ and apply the triangle inequality:

$$
e_{l+1}\le L_l e_l+\epsilon_l,\qquad
e_D\le e_0\prod_{l=0}^{D-1}L_l+
\sum_{j=0}^{D-1}\epsilon_j\prod_{l=j+1}^{D-1}L_l .
$$

Here $e_l=\|\widehat h_l-h_l\|$, D is depth and an empty product is 1. The second line follows by successive substitution. Unmeasured constants may make this bound loose. One sampled head's training residual is not a uniform $\epsilon_l$. Later query drift is a genuine risk. Compare reference-anchored probes, student-anchored probes and full free-running generation.

If the largest reference logit exceeds the runner-up by a margin M and each logit changes by at most $\delta$, the new margin is at least $M-2\delta$. A strict $M>2\delta$ preserves the greedy winner. This does not follow from small mean error. An early token change also changes the subsequent history.

## 3.2 Why a cache norm can mislead

For a same-length, matched-position substitution with the same query, Cauchy–Schwarz gives $|\Delta z_i|\le\|q\|_2\|\Delta k_i\|_2/\sqrt d$. A large error perpendicular to q has zero direct score effect. With keys fixed, the output error from value replacements is at most $\sum_i p_i\|\Delta v_i\|\le m\max_i\|\Delta v_i\|$ by the triangle inequality. These are local bounds and allow poorly reconstructed but rarely read positions.

For fixed text memory, define $a=\log Z_v-\log Z_t$. Then $m=1/(1+e^{-a})$ and $dm/da=m(1-m)\le1/4$. If all visual logits change by at most $\delta$ at fixed length, $e^{-\delta}Z_v\le\widehat Z_v\le e^\delta Z_v$ by termwise comparison. Hence $|\widehat m-m|\le\delta/4$. A different slot count invalidates this termwise argument. This is one reason to test position and compression separately.

## 3.3 What the experiments estimate

For eligible image-pair i let $C_{ia},C_{ib}$ be binary correctness under a declared answer rule. The pair score is $P_i=C_{ia}C_{ib}$. The sample mean estimates the fraction with both answers correct for the selected population. It cannot be reconstructed from the two marginal accuracies without knowing their dependence. A prediction constant across a pair with distinct unique labels cannot earn pair credit. A model can still exploit image artifacts. Include nuisance changes where the answer stays the same, human-audited single-attribute changes and ordinary unfiltered accuracy.

For methods A,B define $D_i=P_{i,A}-P_{i,B}$, $\delta=\mathbb E D_i$ and $u=\Pr(D_i\ne0)$. Since $D_i^2$ is the disagreement indicator, $\mathrm{Var}(D_i)=u-\delta^2$. For N independent pairs the variance of their mean is $(u-\delta^2)/N$. A normal-approximation 95% half-width is $1.96\sqrt{(u-\delta^2)/N}$. Near zero difference and $u=0.2$, 2,000 independent pairs give about 1.96 percentage points. For 1 point, $1.96^2(0.2)/0.01^2=7683.2$, rounded up to 7,684. These are illustrative precision calculations. A test's power also depends on the alternative and decision threshold.

Repeated images or templates induce dependence. Use an image-disjoint sample and paired resampling, then a template-clustered sensitivity analysis. If retaining overlapping images, resample connected components or use a dependence-aware design and report effective cluster counts. Seeds represent variation from training. Do not pretend each seed supplies fresh test images. A finding of “no significant difference” does not prove equivalence. A lower confidence bound above a prespecified negative margin supports a corresponding noninferiority claim.

The source-removal and target-rotation effects require a factorial comparison within a fixed RoPE-ViT checkpoint. Write P1, P0, R1, R0 for the means in [Chapter 1](01-position.md). The interaction is $(R1-R0)-(P1-P0)$. It measures whether the effect of target rotation changes after removing the source phase. Use the same pairs in all four cells and estimate the interval directly on the per-pair contrast. Comparing CLIP with RoPE-ViT also changes pretraining, patch size and features. That comparison cannot identify a pure effect of positional encoding.

## 3.4 Storage and cost claims

For batch size B, decoder depth D, M image slots, H KV heads, head width d and b bytes per scalar, the unexpanded visual cache occupies $2BDMHdb$ bytes. The two tensors are K and V. At B=1, D=32, H=8, d=128 and BF16 (b=2), one slot costs 131,072 bytes. For 256, 64, 196 and 49 slots the costs are 32, 8, 24.5 and 6.125 MiB respectively, using $2^{20}$ bytes per MiB. Check physical padding, dynamic allocation and any KV expansion. These numbers exclude weights and temporary storage.

For the specified 1024-wide flattened features, two distinct dense 1024 × 1024 maps per layer contain 67,108,864 weights, or 128 MiB at BF16. A single 1024 × 4096 embedding projection contains 4,194,304 weights, or 8 MiB. Rank-32 factors in each dense bridge reduce the trainable count to 4,194,304 excluding biases. Equal counts need not imply equal computation. Fully materialized dense maps at M=64 require $2DM(1024)^2$ multiply-accumulates when pooling first. Count actual extraction and memory movement. A narrower visual cache can coexist with higher total memory.

For a fixed image and Q independent questions, let $C_a$ be one-time image preparation including cache building, and $d_a$ the mean subsequent cost per question for method a. Then total cost is $C_a+Qd_a$ under additive sequential execution and retained caches. Compare methods via $(C_A-C_B)+Q(d_A-d_B)$. Sign depends on both terms. If fitting adds a one-off cost F and per-image savings are positive S in the same units, break-even requires at least $\lceil F/S\rceil$ images. These accounting identities do not establish a speedup. Compare measured end-to-end times with prefix reuse on both sides.

## 3.5 Boundary of the mathematical audit

| Established under the stated assumptions | Requires evidence |
|---|---|
| Inverse rotation, relative phases and compatibility condition | Which phase route generalizes and which actual kernels implement it correctly |
| Affine folding, rank and optimization qualifications | Whether KV features provide better sample efficiency |
| Unique conditional ridge solution and contrast weighting | Whether a usable image-conditioned cache can be learned |
| Softmax mass obstruction, conditional gradients and replay invariants | How often mass errors matter and whether interventions restore answers |
| Precision and storage formulas | Effective uncertainty, runtime, energy, stability and full-system memory |

These are analytical derivations for team review. There has been no formal proof-assistant verification, external peer review or new execution on model weights. Proceed to [the V2 proposal](../proposal/V2.md).

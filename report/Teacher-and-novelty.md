# VTLM · Which teacher, which claim?

Exploration memo • 22 December 2026 • Supplements [V2](../proposal/V2.md). No experiment has been run for this memo. All improvements below are hypotheses.

## 1. Resolve the meaning of “teacher”

**Teacher** means the computation we ask a smaller or cheaper computation to imitate. **Student** means the system being fitted. **Reference** can also mean a baseline we never imitate. A ground-truth answer is a human label, and a teacher output is a prediction that can be wrong.

Let E be a frozen vision encoder, D a frozen language decoder, P a trained visual embedding projector, and A the proposed collection of direct maps. For image I and question q there are two paths.

| Ordinary teacher | Student |
|---|---|
| Compute E(I), then P(E(I)). The decoder processes those visual embeddings as extra input positions. Save the visual K/V at every decoder layer. | Compute the same vision features. A(E(I)) writes visual K/V directly in the expected target layout. |
| Process the question with the ordinary visual cache. | Process the same question with the predicted cache. |
| During fitting, expose visual K/V, question queries and local attention responses. | Fit the map on training images and compare responses using the same probes. |
| During evaluation, measure the teacher independently. | For each new image, execute only E, A and the text path of D. No teacher answers or reference cache at inference. |

In V2 the same decoder parameters serve both paths. Conceptually there are two systems. The team need not load two copies of an 8B model. The trained projector is a **source of supervision** even if discarded at deployment. Calling the whole process training-free would conceal it. A direct student trained on human answers alone needs no projector teacher, but usually needs gradients through the frozen decoder.

### Worked example

Take two photos with the same question, “Is the cup on the table?” In the first photo the cup is on the table. In the second it is held above it. Collect the teacher's question-token queries and attention outputs. A mapper can reproduce a teacher that always says “yes” almost perfectly and still get zero strict pairs correct. Therefore measure the teacher's human-scored pair accuracy and its sensitivity to shuffled images **before** using retention as evidence. Report teacher failures and student repairs too. Teacher accuracy is not a mathematical upper bound on student accuracy.

The question is excluded from both visual paths. During fitting, question queries tell us which aspects of the cache to preserve. At deployment the mapper receives only the image. Verify that changing a later question leaves the built visual cache unchanged. A model with a question-conditioned visual resampler or a prompt placing the variable question before the image does not automatically qualify.

## 2. Four ways of obtaining supervision

| Path | Preserves original frozen text-only backbone claim? | What has to be paid for? | What we can learn |
|---|---|---|---|
| **A. Convert an existing VLM** such as [LLaVA-1.5](https://arxiv.org/abs/2310.03744) | No. Freezing a multimodally trained decoder today does not erase prior training. | Calibration forward passes and fitting. Use the existing model as both teacher and receiver. | Does a shared map avoid the reference's visual decoder work on unseen images? |
| **B. Reuse an existing frozen-LM bridge** such as [BLIP-2 OPT](https://arxiv.org/abs/2301.12597) | Yes for the origin of the LM. A trained multimodal bridge still supplied supervision. | Existing bridge training plus the new calibration. | Tests transfer with a historically frozen language backbone without first training our own teacher. |
| **C. Build V2's CLIP → Llama 3 teacher** | Yes if the Llama checkpoint was text-only and its weights remain unchanged. | Fit P on image-language examples and report all extra data, training cost and development search. | Most direct test of the specified model pair. Weak teacher and scarce calibration data are separate failure modes. |
| **D. Use caption-derived responses from the same text-only LM** | Yes. No multimodal teacher is required if captions come from humans. | Human image-caption pairs, text prefill and probes. A generated caption imports a captioner's cost and knowledge. | Can visual features reproduce useful language responses without ever training a multimodal teacher? Higher alignment risk. |

A and C are different claims and should have different result tables. Do not put Vicuna caches into Llama 3. Similar dimensions do not align their coordinates. B's [official implementation](https://github.com/salesforce/LAVIS/blob/main/lavis/models/blip2_models/blip2_opt.py) uses learned query tokens to read image features and freezes OPT. These are latent slots, not raster patches. B is useful as a diagnostic for response fitting with mismatched slots. It is a poor first speed demonstration because its input prefix is already short. Its positions also differ from Llama's. If using B, declare whether the bridge starts before or after the Q-Former and include its cost if retained.

**Recommendation.** First test A on a known grounded model to avoid confounding the quality of a new teacher with the quality of the transfer. Keep C as the original contribution test. If starting from a pretrained multimodal system is unacceptable for the main claim, prioritize C and use A purely as a positive control. D is a distinct exploratory route. Do not launch four full training tracks at once.

### How much training does a teacher need?

[LLaVA's training recipe](https://github.com/haotian-liu/LLaVA#train) used 558K examples for its alignment stage, followed by instruction tuning. This is no minimum-data theorem. V2 uses question-answer supervision and a different decoder. [LiMBeR](https://arxiv.org/abs/2209.15162) establishes that a learned linear input connector can transfer visual features to a frozen LM. It does not supply our expected score. [PORTAL, Table 1](https://arxiv.org/html/2610.18598v1) compares different initializations **after Stage II**. Treat raw PORTAL as an initialization baseline whose immediate frozen-decoder performance is unknown.

Separate three budgets. Keep evaluation images locked. Fix a calibrated teacher while varying the number of images used to fit the student. For a new teacher, plot its ordinary and shuffled pair accuracy, per-question accuracy and output-format failures as teacher training examples increase. The earlier 1K–8K numbers are pilot sizes, not evidence of a sufficient training set. A forced-choice answer-likelihood diagnostic can distinguish generation-format failure from weak discrimination. Report open generation separately.

## 3. Why “fast visual injection” needs a narrower claim

[LVIDA](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Layer-wise_Vision_Injection_with_Disentangled_Attention_for_Efficient_LVLMs_ICCV_2025_paper.pdf) and [HiMix](https://arxiv.org/html/2501.10318v1) already expose projected visual K/V to text queries. Their overlapping authorship and method should be recognized. [ViCA](https://arxiv.org/html/2602.07574v1) removes visual writes and restricts visual reads to selected layers using training. Include an untrained static visual-feature baseline and a trained or faithfully adapted alternative where practical. Compare with [VisPruner](https://arxiv.org/abs/2412.01818) at matched slots and measured latency.

[KV Prediction](https://arxiv.org/abs/2410.08391) targets prefill latency. [Attention Matching](https://arxiv.org/html/2602.16284v1), [ARC-KV](https://arxiv.org/html/2609.36835v1) and [MoMA](https://arxiv.org/html/2612.24377v1) preserve information from an available cache. ARC-KV amortizes anchor selection but fits context-specific weights and values. [RestoreKV](https://arxiv.org/abs/2608.01247) learns a common restoration mechanism but first accesses the full cache. These distinctions motivate three questions for every competitor.

1. Does the original visual decoder prefill have to run on each new image?
2. Does fitting require answer labels, decoder backpropagation, or changes to decoder parameters?
3. At comparable quality, do the learned map, cache writes and text reads together cost less than the best alternative?

**Candidate primary problem.** Can we convert an already grounded visual prefix into direct image-conditioned K/V using only forward calibration runs, a shared map and no per-image fit, while retaining behavior on unseen images and question families? This makes the adaptation cost and supported deployment interface explicit. Contrast fitting is optional. A method fitting ordinary unlabeled prompts can claim no new answer labels during calibration. Complementary pairs selected by differing human answers use additional supervision, even if the loss never sees the answer strings.

**Novelty status.** Targeted search identified strong adjacent work. No exhaustive absence claim. A route-specific gain, credible mechanism or conversion advantage has to survive competitors. A headline is a research question until measured.

## 4. A mathematically testable extension to V2

V2 has a clean conditional value fit. For compressed keys it starts from averaged pre-rotation keys. An alternative is to ask what score each spatial group must contribute to the softmax denominator. The following is a candidate estimator, not a verified first.

**Closest mathematical precedent.** [KVSculpt](https://arxiv.org/html/2603.27819v1) already matches a cache chunk's log-sum-exp and output by optimizing compact entries. The proposed restriction here is one predicted key per fixed spatial group, regressed from shared ViT features across images. This turns each individual group target into a scalar linear prediction for fixed queries. It also forces a grouping that may be worse than a freely optimized cache. Compare on a diagnostic subset with per-image compaction given the full cache, reporting its extra construction cost separately.

Take one already-rotated text query $q$, the teacher's stored visual keys $k_i^*$ and a partition into spatial groups G. Write $d$ for head width. For each group calculate

$$
z_i=q^T k_i^*/\sqrt d,\qquad b_G(q)=\log\sum_{i\in G}e^{z_i}.
$$

Exponentiating recovers the sum of the original unnormalized weights exactly. If all group scores were exact and the text logits unchanged, the joint denominator and each group's attention probability would be exact. The exact group value would be

$$
v_G(q)=\frac{\sum_{i\in G}e^{z_i}v_i^*}{\sum_{i\in G}e^{z_i}}.
$$

Both quantities can depend nonlinearly on q. A static key and value cannot generally represent these functions over every future question. Consequently this is approximation over a distribution of probes. For four logits $(0,0,0,0)$, the correct group score is $\log 4$, while the mean logit is zero. For $(2,0,0,0)$, the correct score is $\log(e^2+3)\approx2.341$ and the mean plus $\log4$ is only 1.886. Even the group-size correction misses unequal contributions.

Let $f_G$ be pooled vision features, $W$ a shared key map and $U_G$ a known target rotation. Estimate the compressed score by

$$
\widehat b_G(q)=q^TU_G W f_G/\sqrt d+\beta_G.
$$

Use $\beta_G=0$ for plain cache compatibility. Compare $\beta_G=\log |G|$ only as a separately costed bias if mask or kernel support exists. The regression target for W is $b_G(q)-\beta_G$. For fixed probes the first term is linear in W. With column-major vectorization the row of the design matrix is $f_G^T\otimes(q^TU_G)/\sqrt d$, where the Kronecker product contains every feature–query product. Fit ridge over images, groups and heads reading the same KV head. This is an exact linear least-squares formulation for **log-score approximation**, not an exact optimization of end-to-end answer likelihood. It uses the matched grid of A or C. B and D do not inherit these groups automatically.

**What can be bounded?** Suppose for one probe the maximum absolute group-logit error is $\epsilon$. Each group contributes between $e^{-\epsilon}$ and $e^{\epsilon}$ times its original weight. Summation preserves these inequalities, so the visual log-total differs by at most $\epsilon$. With the same positive text total, the sigmoid derivative bound in [the evidence note](../mathematics/03-evidence.md) gives visual mass error at most $\epsilon/4$. This version supports different slot counts because the comparison is between matched **groups**. A small mean squared training residual does not bound unseen maximum errors. Correct mass alone does not recover values. Fit the value map using the [joint response regression](../mathematics/02-fitting.md) and evaluate free generation.

**Cost trap.** With 1024 input features and 128 output dimensions, a dense score design has 131,072 coefficients per KV head. Its full Gram matrix alone would take 64 GiB at FP32, before factorization. Do not materialize it on the shared 128 GB system. Consider a matrix-free least-squares solver or a fixed training-only feature subspace. For example 32 source components and 128 outputs give 4,096 coefficients and a 64 MiB FP32 Gram per head. Compare the same source reduction for the pooled ridge baseline. An iterative numerical solution to a quadratic objective is not a one-step fit. Do not form a giant Kronecker matrix or claim cheap fitting without measurements.

**Falsification.** Compare simple pooled keys, pooled keys plus known size bias, score-fitted keys and score-fitted keys plus bias. Use identical features, slot count, value regression, probe bank and independent evaluations. Include a no-change static projected embedding route. Test mass error, output error and real answer retention. If the advantage vanishes with a fixed size correction, keep the simpler correction. If mass improves alone, the new key method has not yet justified its use.

## 5. Preserve the original question without blocking the main study

For D, the earlier caption-to-patch row regression has no natural pairing. Instead collect human captions and run the same text-only decoder on a caption followed by a generic question. Treat the caption positions as the reference memory. Use text probes to construct response targets and a fixed-key visual mapper for the conditional fit. Avoid reference answer leakage and keep downstream text positions controlled. A caption-only text probe is a privileged training signal. The caption cache and visual cache can have different lengths, so explicitly choose a fixed visual key initializer or learned key optimization. There is no warranted claim that the entire system now has a closed-form solution.

Compare several captions per image where available. Evaluate facts mentioned by the captions separately from facts omitted by them. A caption omitting the color gives no reliable explicit color supervision in that example. This is a limitation of the signal, not a universal upper bound on what a student might learn across examples. Include text captions as an information diagnostic, an actual captioner with its runtime for deployment comparisons, and matched input-embedding regressors. This track is the clearest test of the original ambition and the least predictable one.

## 6. What would change the decision?

| Earliest discriminating observation | Decision |
|---|---|
| Native replay fails or the teacher ignores images | Fix the pipeline or change the reference before interpreting mappings. |
| Full-resolution direct transfer fails even with reference keys | Investigate values and source depth. Compression is premature. |
| A cheap static baseline already retains quality | Cost the baseline first. The fitted map needs a measurable advantage. |
| Full-grid works, compressed fails and mass drifts | Test the four key conditions in §4 before developing new losses. |
| A works but C fails | Restrict the contribution to conversion of trained VLMs. |
| C works without a multimodal decoder and across receivers | The original claim gains direct support. Document teacher training separately. |
| D shows a signal | Expand with caption coverage controls before claiming teacher-independent visual reasoning. |

For the primary trial use ordinary unpaired calibration, then add paired supervision separately. Evaluate full-grid and matched compressed prefixes. Measure both absolute task accuracy and change from the native model. Cross at least one new receiver or encoder before arguing generality. Choose a small complementary suite covering ordinary VQA, compositional reasoning and visual grounding, adding OCR only with a clear resolution control. Two receivers crossed with two encoders is useful for isolating interactions, not a conference requirement.

[IJCAI 2027](https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/) lists January 4 and 11. [ICCV 2027](https://iccv.thecvf.com/Conferences/2027/Dates) now lists March 4 enrollment and March 11 submission, Anywhere on Earth. Plan around ICCV if the team chooses the visual systems study. Historical acceptance percentages do not predict this paper's prospects. Preserve the distinction between the locked V2 comparison and this exploratory recommendation. No decision to change the submission target is assumed.

# 2 · What can the mapper learn?

Read [position conventions](01-position.md) first. In this chapter feature matrices use **rows** for positions. A single-column-vector map $Ak$ becomes $k^TA^T$ in row notation. The star marks a frozen reference measurement. It does not assert that the teacher is correct.

## 2.1 The teacher and the target

Let a frozen positionwise projector turn an image grid into one embedding per patch. Run a causal decoder on a fixed leading prompt, those embeddings and a question. Each decoder visual position precedes the entire variable question and answer. By induction over layers, the mask prevents any later token from affecting an earlier visual representation. Thus the reference visual KV block depends only on the image and fixed prefix, provided preprocessing, positional rules and the projector also have no question dependence. A dynamically length-scaled rotary scheme can break this condition. Test equality across different question lengths.

This creates aligned rows for regression. Correspondence means “same grid index of the same crop”. In deeper layers a target row may encode earlier patches as well. A caption token does not supply such correspondence. For a resampler with learned latent slots define explicit alignment separately or fit attention responses.

For any candidate input row x, let Y be its random target row and $\mu(x)=\mathbb E[Y\mid x]$. With finite second moments,

$$
\mathbb E\|Y-f(x)\|^2=\mathbb E\|Y-\mu(x)\|^2+
\mathbb E\|\mu(x)-f(x)\|^2 .
$$

Expand the square and condition the cross term on x. It vanishes since the conditional residual has mean zero. If the same local information permits different causal contexts, even a perfect pointwise learner has irreducible error. A contextual ViT may already contain that information. The equation supplies a condition, not a measured lower bound.

## 2.2 A necessary control for the ViT KV claim

Let H be the exact normalized input of the source attention projection and W its frozen key or value projection. A trainable affine bridge with weights B satisfies

$$
(HW+\mathbf1 b^T)B+\mathbf1 a^T=H(WB)+\mathbf1(b^TB+a^T).
$$

Here $\mathbf1$ broadcasts a bias across rows. This proves that an unconstrained affine H route can reproduce any such KV route. If W is invertible every effective matrix C can be represented by $B=W^{-1}C$. Multiplication by invertible W also preserves rank. Per-head restrictions and parameter sharing can change the class. A nonlinearity **after** an unrestricted first affine map need not break the equivalence. Concatenating matched inputs from multiple blocks simply makes W block diagonal.

A common post-map receiver rotation preserves equality. For P0/P1 the **source** rotation varies by patch. The effective matrix is then position-dependent and cannot generally be folded into a single spatially shared map. Compare with a feature route including the same fixed positional transformation or treat it as a combined feature-and-position intervention. Residual hidden states taken after the block are a separate baseline.

Even with equivalent functions the parameter penalty changes. In the invertible bias-free case ordinary ridge on B corresponds to penalizing $\|W^{-1}C\|_F^2$ with $C=WB$. Ordinary gradient descent with learning rate $\eta$ gives

$$
\nabla_B J=W^T\nabla_C J,\qquad C^+=C-\eta WW^T\nabla_C J .
$$

This follows by differentiating $C=WB$. It assumes a loss depending on B only via C and no optimizer rescaling. A measured gain could reflect this weighting. A matched generalized ridge penalty, whitened features and identical initial functions help distinguish the explanations. Do not invert an ill-conditioned W numerically just to run this control.

## 2.3 Full-grid ridge and the correct target for each phase

Suppose X stacks n training rows of f features and Y their d-dimensional targets. For a linear map B minimize

$$
J(B)=n^{-1}\|XB-Y\|_F^2+\lambda\|B\|_F^2.
$$

The squared Frobenius norm sums squared entries. The derivative vanishes when

$$
(X^TX/n+\lambda I)B=X^TY/n.
$$

For every nonzero vector v, the quadratic form is $\|Xv\|^2/n+\lambda\|v\|^2>0$ for $\lambda>0$. The matrix is positive definite and the global solution unique. This convention uses mean error per row. A summed loss needs penalty $n\lambda$. Center X and Y for an unpenalized intercept. Use QR on an augmented system or a stable positive-definite solve if well conditioned. Forming normal equations squares the unregularized design condition number. Avoid explicit inverses.

**Fair cache comparison.** Let $k_i^*$ be the actual reference key after rotation, and $U_i$ the candidate's final orthogonal operation. A feature column $f_i$ gives the post-operation prediction $U_i B^T f_i$. Then

$$
\|U_i B^T f_i-k_i^*\|^2=\|B^T f_i-U_i^T k_i^*\|^2.
$$

The correct row target in Y is $(U_i^Tk_i^*)^T$. For C1/R1/P1 under matched indices this is the pre-rotation teacher key. For C0/R0/P0 it is the **post-rotation** teacher key if the goal is matching the stored cache. Giving all arms pre-rotation targets and disabling the last rotation at inference would also change the desired cache. Report that as a frozen intervention separately from refitting. A no-rotation mapper could still learn position implicitly. For compressed cells choose one common approximate stored target first, then apply the same identity. Exact aligned targets exist only at full length. Response fitting avoids the need for compressed ground truth.

## 2.4 What a query receives

For one receiver head and one text query q already rotated, let $z_i=q^Tk_i/\sqrt d$ be visual logits, $s_j$ allowed nonvisual logits, and $v_i,u_j$ their respective values. Assume at least one visible position in each block. Define

$$
Z_v=\sum_i e^{z_i},\quad Z_t=\sum_j e^{s_j},\quad
m=\frac{Z_v}{Z_v+Z_t},\quad
r_v=\frac{\sum_i e^{z_i}v_i}{Z_v},\quad
r_t=\frac{\sum_j e^{s_j}u_j}{Z_t}.
$$

The joint output is $o=mr_v+(1-m)r_t$ by splitting the softmax sum. Here m is **visual probability mass**, while $r_v$ is what the visual block alone would return. For a candidate and a reference sharing q and text memory,

$$
\widehat o-o^*=\widehat m(\widehat r_v-r_v^*)+
(\widehat m-m^*)(r_v^*-r_t).
$$

Thus either wrong retrieved content or wrong mass can matter, and their errors may cancel. Matching both suffices for the same output. For a fixed query, equality for *every* possible text value vector with fixed positive text mass also forces equal coefficients of $r_t$, hence equal m and $r_v$. One isolated output cannot identify the keys or values uniquely. Simultaneously permuting final KV pairs leaves each weighted sum unchanged.

**Compression counterexample.** Two identical visual keys of score 0 and value 1 compete with one text entry of score 0 and value 0. The answer is 2/3. Merging the two visual entries gives 1/2. At zero query, any finite dot-product keys give equal scores, hence $m=M/(M+T)$ with M visual and T text positions. No key-only change can preserve mass for every query if M shrinks and T stays positive. A zero query need not occur in a real model. This disproves a universal guarantee.

For a group of g identical keys the sum is $g e^z=e^{z+\log g}$. A score bias of $\log g$ plus the group's mean value is exact for such groups, including nonidentical values. For varying keys a single representative plus bias is generally insufficient. The log-sum-exp of the group has Hessian equal to the softmax-weighted covariance of its keys divided by d, obtained by differentiating the normalized weighted mean. A linear score plus bias has zero Hessian. Equality for all queries therefore forces coincident keys, since every finite softmax weight is positive. Treat log-size bias as an additional diagnostic requiring deployment support. Related ideas appear in [attention matching](https://arxiv.org/abs/2602.16284).

## 2.5 Response regression without matching slot counts

With candidate keys fixed, define jointly normalized $p_i=e^{z_i}/(Z_v+Z_t)$ and $c=\sum_j e^{s_j}u_j/(Z_v+Z_t)$. Stack predicted visual values as $V=FB$ with $F\in\mathbb R^{M\times f}$, $B\in\mathbb R^{f\times d}$. In row convention

$$
\widehat o=p^TFB+c,\qquad x=p^TF,\qquad y=o^*-c.
$$

The exact residual is $xB-y$. The teacher output uses its own denominator, and c uses the **candidate** denominator. Stack one row per training probe, including all query heads sharing this layer's KV head. Teacher and student can have different numbers of visual positions. If learning a constant per-slot bias, append ones to F before the weighted sum. The resulting design column is m, not 1. An ordinary regression intercept after attention would describe a different model.

For a complementary image pair a,b and a common anchor (the same q and nonvisual memory), compute both reference outputs on their respective visual blocks and both candidate responses. Repeat for the other image's anchor. Use actual question-token queries and only causally visible text positions. Each swapped reference is a controlled local intervention, distinct from running the whole decoder on the swapped image. Replaying **both** teacher and candidate with identical anchors isolates this interface. It can also create unfamiliar query-image combinations. Evaluate the true decoder separately.

Let $D\in\mathbb R^{r\times n}$ contain one +1 and one −1 per row for the selected contrasts. Let $E=XB-Y$ and $\gamma\ge0$. Our candidate shared fit is

$$
J(B)=\|E\|_F^2/n+\gamma\|DE\|_F^2/r+\lambda\|B\|_F^2.
$$

Setting $G=I/n+\gamma D^TD/r$ gives

$$
\nabla_B J=2X^TG(XB-Y)+2\lambda B,\qquad
(X^TGX+\lambda I)B=X^TGY .
$$

The second directional derivative along nonzero H is $2\|XH\|_F^2/n+2\gamma\|DXH\|_F^2/r+2\lambda\|H\|_F^2>0$. This proves uniqueness for positive λ with all coefficients penalized. If a bias is exempt, check that no unpenalized direction lies in the design null space. When there are no pairs omit the entire contrast term. D never needs dense storage.

**What the term can and cannot do.** For disjoint exhaustive pairs $n=2r$. In coordinates $e_+=(e_a+e_b)/\sqrt2$ and $e_-=(e_a-e_b)/\sqrt2$, the contribution per pair is

$$
\big(\|e_+\|^2+(1+4\gamma)\|e_-\|^2\big)/n .
$$

It changes the relative weight of difference errors. It supplies no missing visual evidence. A constant error shared by a pair is invisible to the difference term. Replacing $D^TD$ by its diagonal preserves individual weights and removes cross terms. In this balanced case the data loss simply scales by $1+2\gamma$, equivalent to ordinary ridge at $\lambda/(1+2\gamma)$. Compare equal regularization searches and degree-preserving re-pairings. This derivation motivates a test of pairing rather than a claim of originality for quadratic regression.

## 2.6 The nonlinear boundary

For fixed q, a visual logit perturbation gives

$$
\frac{\partial o}{\partial z_i}=p_i(v_i-o),\quad
\frac{\partial m}{\partial z_i}=p_i(1-m).
$$

Differentiate the joint softmax using $\partial p_j/\partial z_i=p_j(\mathbf1_{i=j}-p_i)$ and sum over all outputs or only the visual subset. With a scalar loss gradient g on o and h on m, the visual key gradient is

$$
\nabla_{k_i}\mathcal L=\frac{p_i}{\sqrt d}\big[g^T(v_i-o)+h(1-m)\big]q.
$$

Hence projected keys affect both routing and text competition. A bridge with final rotation U receives the gradient multiplied by $U^T$. Very small visual probabilities may reduce key gradients. A finite training bank spans a subspace of queries. Any key perturbation orthogonal to every observed query leaves those logits unchanged, yet may change future responses. Test unseen questions.

One option is alternating an exact conditional value solve with a key update using response and mass residuals. With fixed probes, fixed objective and key steps accepted only when the objective does not increase, loss values converge because they are nonincreasing and bounded below. This gives no global optimality, parameter convergence or end-to-end guarantee. Probe refresh changes the objective. A constrained rank factorization also cannot automatically claim the unrestricted ridge optimum.

**Next** · [What can be established at the system level](03-evidence.md)

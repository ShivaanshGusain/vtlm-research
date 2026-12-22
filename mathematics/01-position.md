# 1 · What happens to position when a vision key enters Llama?

**Scope.** One image followed by text, a fixed leading prompt, frozen encoders, and unscaled orthogonal rotary embeddings with fixed frequencies. We synthesize keys and values for text queries. The decoder never needs to issue a visual query on this route. The source ViT still uses its own queries internally. All identities here are in real arithmetic. Cache precision, attention kernels and actual checkpoint conventions require later verification.

## 1.1 Coordinates, models and notation

Use column vectors in this chapter. A superscript T means transpose. Let $u=(x,y)$ be a patch column and row, starting at zero on a grid of width $w$ and height $h$. The row-major patch number is $i=x+wy$. If $b$ leading tokens precede the image, an uncompressed target visual position is $s=b+i$. The text query position is $t$. Do not confuse these with physical memory indices.

| Source at 224 pixels per side | Grid without CLS | Blocks, heads, width per head | How position enters |
|---|---|---|---|
| [OpenAI CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/blob/main/config.json) | 16 × 16 | 24, 16, 64 | [Learned table added before attention](https://github.com/openai/CLIP/blob/main/clip/model.py) |
| [RoPE-ViT DeiT-L/16 axial or mixed](https://github.com/naver-ai/rope-vit/blob/main/models/vit_rope.py) | 14 × 14 | 24, 16, 64 | Patch Q and K rotate per head. The class token bypasses this rotation. Check the optional absolute-position setting. |

The proposed [Llama 3 8B receiver configuration](https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json) has 32 layers, 32 query heads and 8 KV heads of width 128. Four query heads share a KV head (grouped-query attention). The 16 × 64 source and 8 × 128 receiver both flatten to 1024 key features. Head boundaries and rotary pairs are different. Verify all dimensions and the frequency base on the selected checkpoint. Do not infer frequencies from tensor shape or use a library default.

## 1.2 What a rotation does

In one two-coordinate plane define

$$
R(\phi)=\begin{bmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{bmatrix}.
$$

Matrix multiplication and the angle-addition identities give $R(a)R(b)=R(a+b)$ and $R(a)^T=R(-a)$. Consequently $R(a)^TR(a)=I$, so squared length is unchanged. Replace each pair by an independent rotation. The symbol $\bigoplus$ places these small matrices on the diagonal, with zeros elsewhere. For a standard even-width Llama head of width $d$ and base $\theta$,

$$
L(t)=\bigoplus_{j=0}^{d/2-1}R(t\omega_j),\qquad
\omega_j=\theta^{-2j/d}.
$$

Here $\omega_j$ is radians per token. Let $q,k$ be an unrotated query and key. The scaled attention score is

$$
\ell(t,s)=\frac{(L(t)q)^T L(s)k}{\sqrt d}
=\frac{q^T L(s-t)k}{\sqrt d}.
$$

This is a relative-position identity for the **explicit phase**. The content vectors may also depend on context. With fixed content and a common offset $a$, $(s+a)-(t+a)=s-t$. Adding the same offset to every rotary position therefore leaves scores unchanged. This result presumes unchanged masks and no other positional changes. See [RoFormer](https://arxiv.org/abs/2104.09864) and [Meta's implementation](https://github.com/meta-llama/llama3/blob/main/llama/model.py).

**Worked example.** Suppress the common scale. For $q=k=(1,0)^T$, a single frequency of 1, $t=5$ and $s=2$, the rotated score is $\cos(3)\approx-0.9900$. With an unrotated key it is $\cos(5)\approx0.2837$. Shift both positions forward by one. The first number is unchanged, while the second becomes $\cos(6)\approx0.9602$. Equal vector norms can produce very different probabilities. This is an algebra example, not a prediction of task quality.

## 1.3 Two-dimensional RoPE

The [RoPE-ViT paper](https://arxiv.org/abs/2403.13298) and [implementation](https://raw.githubusercontent.com/naver-ai/rope-vit/main/models/vit_rope.py) use phases of the form

$$
S(u)=\bigoplus_j R(\alpha_j x+\beta_j y).
$$

In axial RoPE, each pair uses either $x$ or $y$. In mixed RoPE a frequency vector $(\alpha_j,\beta_j)$ can use both. Suppressed layer and head indices matter, especially for learned mixed frequencies. As before,

$$
S(u)^T S(v)=S(v-u).
$$

The source score can depend on both differences independently. If a stored visual key is $k^{post}_u=S(u)k^{pre}_u$, then

$$
S(u)^T k^{post}_u=k^{pre}_u.
$$

This removes exactly that multiplication. Earlier blocks have already used spatial attention. Their outputs, and hence the current pre-rotation key and value, may carry spatial information. For CLIP the input is a patch projection plus a learned position vector. Subsequent normalization, attention and nonlinear maps preclude a general subtraction at depth. There is no CLIP inverse rotary operation.

**A limiting case worth testing.** A pure rotary ViT's first-block pre-rotation patch projections are position-independent for identical patches when embedding and normalization are shared and no other position signal exists. A permutation of those patches merely permutes those K/V rows. If the bridge is shared per row, there is no pooling and no target position signal, the visual softmax numerator and denominator are unchanged by that permutation. Such a decoder cannot distinguish rearrangements from these rows alone. Proof follows by reindexing both sums. The conclusion need not hold after a spatial ViT layer, after spatial pooling, with a position-dependent bridge or with CLIP absolute embeddings. This motivates a first-block and a deep-block comparison.

## 1.4 The three requested routes and their controls

Let $A$ map concatenated source key features into one receiver head. Suppress its bias. For multiple source heads, $S$ below is their block diagonal matrix in the source's actual feature order. $L$ acts in receiver coordinates.

| Route | Key physically available to text attention | Question answered |
|---|---|---|
| C1 · CLIP with target phase | $L(s)Ak_{\rm CLIP}$ | Does the receiver benefit from its ordinary visual-prefix phase? |
| C0 · CLIP without target phase | $Ak_{\rm CLIP}$ | Can the stored visual features alone supply sufficient position information? |
| R1 · Remove source phase and apply target phase | $L(s)AS(u)^Tk^{post}_u$ | How well does data in the source pre-rotation basis transfer? |
| R0 · Remove source phase only | $AS(u)^Tk^{post}_u$ | Does a target phase help conditional on source removal? |
| P1 · Retain both | $L(s)Ak^{post}_u$ | Does an explicit source phase help when a target phase is present? |
| P0 · Retain source phase only | $Ak^{post}_u$ | Is a mapped source phase sufficient? |

C0 has precedent in [HiMix `3.2.2](https://arxiv.org/html/2501.10318v1). For this controlled comparison text Q and text K always use the ordinary receiver rotations and fixed text indices. For an unrotated visual key the cross score is $q^TL(-t)Ak/\sqrt d$. It is equivalent, for this dot product, to assigning every mapped key the phase of position zero. It is generally sensitive to a common offset. It need not erase spatial content. A common nonzero anchor $L(b)$ is an optional offset-control arm if $b$ moves with the prompt.

The [Llama implementation](https://raw.githubusercontent.com/meta-llama/llama3/main/llama/model.py) caches rotated K and unrotated V. Only rotate once. Directly tapping pre-rotation vision K is preferable to numerically undoing a rotation. Verify the two agree. Values do not receive explicit RoPE in either cited implementation. Keep value fitting fixed for a key intervention and refit separately for a best-system comparison.

## 1.5 Can 2D positions be converted into 1D without loss?

**Index versus geometry.** A finite grid can be reconstructed from $i$ using $x=i\bmod w$ and $y=\lfloor i/w\rfloor$. But horizontal neighbors differ by 1, vertical neighbors by $w$, and a row wrap also differs by 1. At width 16 the move $(15,0)\to(0,1)$ has the same index difference as $(0,0)\to(1,0)$. A function of the index difference alone cannot distinguish them. Text reading a visual cache is a different interaction from patch-to-patch attention. Distorted grid distances alone do not prove inferior answers.

**When can a shared linear map absorb the difference?** Ignore the common prefix offset by factoring out $L(b)$. Suppose retaining a source phase and applying a fixed map should exactly equal a receiver rotation of the mapped content for all positions and vectors. This requires

$$
A S(x,y)=L(x+wy) A.
$$

Evaluate at $(1,0)$ and $(0,1)$ for a grid with both axes. Then $A S_x=L(1)A$ and $A S_y=L(w)A$, with $S_x=S(1,0)$ and $S_y=S(0,1)$. These are also sufficient by repeated multiplication. Combining them yields $A(S_y-S_x^w)=0$.

For an individual source plane j and target plane l, write a real-linear two-dimensional map in complex coordinates as $z\mapsto az+b\bar z$ (four real coefficients). Multiplication by $e^{i\phi}$ is rotation by $\phi$. Equating the coefficients of $z$ and $\bar z$ for both axes shows that a nonzero block requires

$$
(\alpha_j,\beta_j)\equiv \pm(\omega_l,w\omega_l)\pmod{2\pi}
$$

with **the same sign on both axes**. Frequency matching is exceptional for axial and arbitrary learned mixed phases. For example an x-only source would need $w\omega_l$ to be a multiple of $2\pi$. Where no planes match, the only exact shared map under these assumptions is zero. This rules out generic exact phase conversion by a fixed linear map, not approximate fitting on particular data or position-conditioned mappings.

**Implication.** R1 explicitly uses the coordinate twice to change bases. It neither requires matching frequencies nor claims to reproduce a visual attention geometry in Llama. The relevant outcome is receiver behavior. See also [Revisiting Multimodal Positional Encoding](https://arxiv.org/abs/2510.23095) and the distinct multi-image problem in [Pair-Decoupled RoPE](https://arxiv.org/abs/2612.06572).

**Trace one actual index.** In the 14 × 14 rotary branch, take $(x,y)=(3,2)$ and one fixed leading token. Then $i=31$, $s=32$ and the first text position is $t=197$. An axial x-plane of frequency 1 has rotated through 3 radians and a y-plane of frequency 1 through 2. Invert each in its own plane. For a mixed plane invert $3\alpha_j+2\beta_j$ instead. After mapping, the first target plane rotates by 32 radians and the query by 197, leaving a relative phase of −165 radians. The next target plane uses $-165\cdot500000^{-2/128}$ for the cited Llama configuration. There is no need for a correspondence between a specific x-plane and a Llama plane.

At 2×2 compression the same patch lies in the cell whose top-left corner is $(2,2)$. Its original-grid anchor is $s_G=31$. With fixed text position 197 the first plane sees −166 radians. In the alternative contiguous layout the cell index is $1+7\cdot1=8$, its position is 9 and the first text position is 50, giving −41 radians. These are different experiments even when the content vectors and slot count agree.

## 1.6 Compression, fitting and operational pitfalls

For a cell $G$ with weights $a_i$ summing to one, the phase-removal route uses

$$
\widehat k_G=L(s_G)A\sum_{i\in G}a_i S(u_i)^T k_i^{post}.
$$

Removing a representative rotation after pooling gives different coefficients $S(u_G)^TS(u_i)$ on pre-rotation keys. They equal identity only under special conditions. With two identical vectors rotated by 0 and $\pi$, the pooled rotated key vanishes, while undoing each first recovers the vector. Apply the same principle to reference targets. Pool teacher pre-rotation keys, then rotate once at the declared target anchor. P0/P1 intentionally pool post-rotation features.

Use the original top-left patch's target position for the primary compressed comparison and retain the teacher's text positions. Also measure contiguous positions separately. An attention implementation that determines causal visibility from physical cache length may mishandle holes. Verify exact allowed rows. For C0/R0/P0 hold text positions identical across primary arms. Separate the question of which visual rotations work from shortening the text offset.

Finally, Meta's [adjacent-pair complex view](https://github.com/meta-llama/llama3/blob/main/llama/model.py) and the [Transformers split-half layout](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/llama/modeling_llama.py) require consistent weight and channel order. If coordinates are permuted by $P$, the matching rotation is $PRP^T$. Verify actual frequencies, scaling, layout and the pre/post hook on each checkpoint. An inverse using the wrong basis can preserve norms while silently corrupting scores.

**Next** · [Fitting and identifiability](02-fitting.md)

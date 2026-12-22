# VTLM · Visual memory for a frozen language model

Research workspace · 22 December 2026 · First measured-gap pilot

**GX10 only** · [What to download and how to run](pilot/README.md) · [Locked pilot protocol](pilot/PROTOCOL.md)

Can a shared mapper construct a visual KV prefix without a full visual decoder pass, while preserving the evidence needed for previously unseen questions?

## Reading order

1. [Position and RoPE](mathematics/01-position.md) — 1D and 2D rotations, the six routes, limitations of a shared map and pooling order.
2. [Mapping and regression](mathematics/02-fitting.md) — exact target conventions, affine folding, attention mass, conditional ridge, contrast controls and gradients.
3. [Evidence and bounds](mathematics/03-evidence.md) — exact replay, drift, statistical uncertainty and resource accounting.
4. [Proposal V2](proposal/V2.md) — hypotheses, prior art, baselines, decision criteria and planned measurements.
5. [Research report](report/Research-report.md) — changes, evidence status and future interpretation.
6. [GX10 environment](environment/GX10.md) — NVIDIA 25.08-py3, Python 3.12 and uv constraints.

The dated documents are internal, AI-assisted research notes. Render with a Markdown reader supporting LaTeX math. The experiment entry point is in pilot/. The root main.py remains the original uv stub. No device results are included. The earlier material in the parent workspace is preserved separately.

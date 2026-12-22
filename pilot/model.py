"""Batch-one LLaVA 1.5 pilot. Transformers 4.55.4 Llama layer API."""
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

EIGHT = frozenset((0, 1, 7, 8, 9, 10, 11, 14))


def layers(cache, depth):
    return [cache[i] for i in range(depth)]


def split_cache(cache, start, end):
    # Independent storage: neither the prompt suffix nor an alias of it survives.
    return tuple([tuple(x[:, :, a:b].clone() for x in pair) for pair in cache]
                 for a, b in ((0, start), (start, end)))


def assemble(prefix, visual, active):
    return [tuple(torch.cat((x, y), dim=2) for x, y in zip(pair, visual[i]))
            if i in active else pair for i, pair in enumerate(prefix)]


class ReadPrefix:
    """LlamaAttention only needs update(). Always return fresh joined tensors."""
    def __init__(self, entries):
        self.entries = entries

    def update(self, k, v, layer_idx, cache_kwargs=None):
        pk, pv = self.entries[layer_idx]
        return torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)


def relative(x, ref):
    return ((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-8)).item()


def check_logits(native, replay, tolerance):
    delta = relative(replay, native)
    top = native.float().topk(2).values
    # Native top-1 minus top-2 logit: a near-zero margin explains an argmax flip from rounding.
    result = dict(relative=delta, max_abs=(native.float()-replay.float()).abs().max().item(),
                  token=native.argmax().item(), replay_token=replay.argmax().item(),
                  native_margin=(top[0]-top[1]).item())
    if not delta <= tolerance or result["token"] != result["replay_token"]:
        raise RuntimeError(f"Replay divergence: {result}")
    return result


class Pilot:
    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        self.core = model.model
        self.lm = self.core.language_model
        self.blocks = self.lm.layers
        self.all = frozenset(range(len(self.blocks)))
        self.selected = EIGHT & self.all
        self.device = model.device
        self.dtype = model.dtype
        self.slots = model.config.image_seq_length
        self.ridge = None

    def bounds(self, ids):
        indices = (ids[0] == self.model.config.image_token_index).nonzero().flatten()
        if ids.shape[0] != 1 or indices.numel() != self.slots:
            raise ValueError("Expected one expanded image placeholder span")
        start, end = indices[0].item(), indices[-1].item()+1
        if end-start != self.slots or not 0 < start < end < ids.shape[1]:
            raise ValueError("Expected leading text, image, then question")
        return start, end

    def features(self, pixels):
        if self.model.config.vision_feature_select_strategy != "default":
            raise ValueError("Expected CLS removal")
        states = self.core.vision_tower(pixels, output_hidden_states=True).hidden_states
        h = states[self.model.config.vision_feature_layer][:, 1:]
        if h.size(1) != self.slots:
            raise ValueError("Image resolution and token count disagree")
        return h, self.core.multi_modal_projector(h)

    def native(self, ids, pixels, cache=False):
        result = self.model(input_ids=ids, pixel_values=pixels,
                            use_cache=cache, logits_to_keep=1)
        return result.logits[0, -1], result.past_key_values

    def prefix(self, ids):
        return layers(self.lm(input_ids=ids, use_cache=True).past_key_values, len(self.blocks))

    def static(self, h, z, start, active, fitted=False):
        """Projected image is unchanged across depth; only per-layer norm, K,V and RoPE."""
        positions = torch.arange(start, start+self.slots, device=z.device)[None]
        cos, sin = self.lm.rotary_emb(z, positions)
        out = {}
        for i in sorted(active):
            block = self.blocks[i]
            a = block.self_attn
            x = block.input_layernorm(z)
            shape = (1, self.slots, -1, a.head_dim)
            k = a.k_proj(x).view(shape).transpose(1, 2)
            # Same rotary operation as the pinned receiver, exactly once per key.
            _, k = apply_rotary_pos_emb(k, k, cos, sin)
            if fitted and i != 0:
                weight, bias = self.ridge[i]
                v = h @ weight + bias
            else:
                v = a.v_proj(x)
            out[i] = (k, v.view(shape).transpose(1, 2))
        return out

    def read(self, suffix, entries, offset):
        """Keep original RoPE coordinates even in layers with no physical image rows."""
        x = self.lm.embed_tokens(suffix)
        n = x.shape[1]
        pos = torch.arange(offset, offset+n, device=x.device)
        rope = self.lm.rotary_emb(x, pos[None])
        cache = ReadPrefix(entries)
        masks = {}
        for i, layer in enumerate(self.blocks):
            length = entries[i][0].size(2)
            if length not in masks:
                # 0 for visible prefix and causal text. No padding at batch one.
                mask = x.new_full((n, length+n), torch.finfo(x.dtype).min)
                masks[length] = mask.triu(diagonal=length+1)[None, None]
            x = layer(x, attention_mask=masks[length], position_ids=pos[None],
                      past_key_value=cache, use_cache=True, cache_position=pos,
                      position_embeddings=rope)
        return self.model.lm_head(self.lm.norm(x[:, -1:]))[0, -1]

    def replay(self, ids, pixels, choices):
        start, end = self.bounds(ids)
        tol = 0.01 if self.dtype == torch.bfloat16 else 0.0001
        logits, cache = self.native(ids, pixels, True)
        leading, visual = split_cache(layers(cache, len(self.blocks)), start, end)
        del cache
        fresh = self.prefix(ids[:, :start])
        err = max(relative(x, y) for p, q in zip(fresh, leading) for x, y in zip(p, q))
        h, z = self.features(pixels)
        static0 = self.static(h, z, start, {0})[0]
        layer0 = max(relative(x, y) for x, y in zip(static0, visual[0]))
        if not (err <= tol and layer0 <= tol):
            raise RuntimeError(f"Prefix or layer-zero mismatch {err=} {layer0=}")
        # Recompute the entire suffix for each step to avoid shared mutable caches.
        entries = assemble(leading, visual, self.all)
        steps = []
        for j in range(3):
            if j:
                logits, _ = self.native(ids, pixels, True)
            alt = self.read(ids[:, end:], entries, end)
            steps.append(check_logits(logits, alt, tol))
            if j == 0 and logits[choices].argmax() != alt[choices].argmax():
                raise RuntimeError("Constrained replay decision mismatch")
            ids = torch.cat((ids, logits.argmax().view(1, 1)), dim=1)
        return dict(prefix_error=err, layer0_error=layer0, steps=steps)

    def static_run(self, ids, pixels, arm):
        start, end = self.bounds(ids)
        active = self.selected if arm.endswith("8") else self.all
        prefix = self.prefix(ids[:, :start])
        if arm == "blind":
            return self.read(ids[:, end:], prefix, end)
        h, z = self.features(pixels)
        visual = self.static(h, z, start, active, fitted=arm.startswith("ridge"))
        return self.read(ids[:, end:], assemble(prefix, visual, active), end)

    def diagnostics(self, ids, pixels):
        start, end = self.bounds(ids)
        _, cache = self.native(ids, pixels, True)
        prefix, real = split_cache(layers(cache, len(self.blocks)), start, end)
        del cache
        static = self.static(*self.features(pixels), start, self.all)
        yield "native8", self.read(ids[:, end:], assemble(prefix, real, self.selected), end)
        for name, native_part in (("trueV", 1), ("trueK", 0)):
            mixed = [(real[i][0], static[i][1]) if native_part == 0
                     else (static[i][0], real[i][1]) for i in range(len(real))]
            yield name, self.read(ids[:, end:], assemble(prefix, mixed, self.all), end)

    def training_rows(self, ids, pixels, rows):
        start, end = self.bounds(ids)
        h, z = self.features(pixels)
        # Only the image and fixed prefix enter calibration. No question or answer.
        embedded = torch.cat((self.lm.embed_tokens(ids[:, :start]), z), dim=1)
        cache = self.lm(inputs_embeds=embedded, use_cache=True).past_key_values
        values = [cache[i][1][0, :, start:end].transpose(0, 1)[rows].flatten(1)
                  for i in range(1, len(self.blocks))]
        return h[0, rows].float(), torch.stack(values).float()


class Ridge:
    """Streaming sufficient statistics. Preserve layer zero. No sample-sized cache.

    Moments are accumulated about a fixed reference (the first batch's means).
    Centered statistics are shift-invariant, and the shift avoids FP32 cancellation
    from large, nearly constant feature dimensions in raw-moment centering."""
    def __init__(self):
        self.n = 0

    def add(self, x, y):
        if not self.n:
            self.cx = x.mean(0)
            self.cy = y.mean(1)
            self.sx = x.new_zeros(x.size(1))
            self.sy = y.new_zeros(y.size(0), y.size(2))
            self.xx = x.new_zeros(x.size(1), x.size(1))
            self.xy = x.new_zeros(y.size(0), x.size(1), y.size(2))
        x = x - self.cx
        y = y - self.cy[:, None]
        self.n += len(x)
        self.sx += x.sum(0)
        self.sy += y.sum(1)
        self.xx.addmm_(x.T, x)
        self.xy.baddbmm_(x.T.expand(y.size(0), -1, -1), y)

    def solve(self, dtype, alpha=0.001):
        mean = self.sx.double()/self.n
        gram = self.xx.double() - self.n*torch.outer(mean, mean)
        gram = (gram + gram.T)/2
        penalty = alpha*gram.diagonal().mean()
        if not penalty > 0:
            raise ValueError("Degenerate calibration features")
        gram.diagonal().add_(penalty)
        chol = torch.linalg.cholesky(gram)
        maps = {}
        for i, xy in enumerate(self.xy):
            rhs = xy.double() - torch.outer(mean, self.sy[i].double())
            w = torch.cholesky_solve(rhs, chol)
            # Undo the reference shift: intercept uses the true feature and target means.
            bias = (self.cy[i].double() + self.sy[i].double()/self.n) - (self.cx.double() + mean) @ w
            if not (w.isfinite().all() and bias.isfinite().all()):
                raise ValueError("Invalid ridge solve")
            maps[i+1] = (w.to(dtype), bias.to(dtype))
        return maps, penalty.item()

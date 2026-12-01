"""Fused single-forward multi-head classifier/gate with sparse inference, calibration, and INT8 export."""
from __future__ import annotations

import base64
import json
import os
import pathlib
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import FeaturizerConfig, TrustPolicy, from_dict, to_dict
from .core import autograd as ag
from .core.nn import Adam, LayerNorm, Linear, Module, pack_int8, unpack_int8
from .core.text import HashedFeaturizer
from .errors import RakhshError


@dataclass
class HeadSpec:
    name: str
    kind: str  # "ordinal" | "categorical" | "binary"
    labels: list[str]
    pos_weight: float = 1.0
    loss_weight: float = 1.0
    abstain_below: float = 0.55

    @property
    def out_dim(self) -> int:
        if self.kind == "binary":
            return 1
        if self.kind == "ordinal":
            return len(self.labels) - 1
        return len(self.labels)


@dataclass
class MultiHeadConfig:
    featurizer: FeaturizerConfig = field(
        default_factory=lambda: FeaturizerConfig(
            dim=12288, char_ngrams=(3, 4), use_words=True, use_bigrams=True, signed_hash=True, structural=True
        )
    )
    h1: int = 96
    h2: int = 64
    lr: float = 0.012
    weight_decay: float = 5e-4
    batch_size: int = 128
    steps: int = 1400
    input_dropout: float = 0.22
    hidden_dropout: float = 0.15
    label_smoothing: float = 0.03
    seed: int = 11


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _head_probs(z: np.ndarray, kind: str, temp: float = 1.0) -> np.ndarray:
    zt = z / max(float(temp), 1e-4)
    if kind == "binary":
        p1 = _sigmoid(zt.reshape(-1, 1))
        return np.concatenate([1.0 - p1, p1], axis=1)
    if kind == "ordinal":
        h = _sigmoid(zt)
        surv = np.cumprod(np.concatenate([np.ones((len(h), 1), dtype=h.dtype), 1.0 - h], axis=1), axis=1)
        return np.concatenate([h * surv[:, :-1], surv[:, -1:]], axis=1)
    zt = zt - zt.max(axis=1, keepdims=True)
    p = np.exp(zt)
    return p / (p.sum(axis=1, keepdims=True) + 1e-12)


def _head_nll(z: np.ndarray, y: np.ndarray, kind: str, temp: float) -> float:
    p = _head_probs(z, kind, temp)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


class _FusedNet(Module):
    def __init__(self, dim: int, h1: int, h2: int, out_dim: int, seed: int):
        rng = np.random.default_rng(seed)
        self.l1 = Linear(dim, h1, rng)
        self.ln = LayerNorm(h1)
        self.l2 = Linear(h1, h2, rng)
        self.heads = Linear(h2, out_dim, rng)
        self.wide = Linear(dim, out_dim, rng)
        self.wide.W.data *= 0.1  # small init so trunk and wide branch co-adapt

    def forward(self, x: ag.Tensor, drop_mask: np.ndarray | None = None) -> ag.Tensor:
        h = ag.silu(self.ln(self.l1(x)))
        if drop_mask is not None:
            h = ag.mul(h, drop_mask)
        h2 = ag.silu(self.l2(h))
        return ag.add(self.heads(h2), ag.matmul(x, self.wide.W))


class MultiHeadDecider:
    def __init__(self, name: str, heads: list[HeadSpec], cfg: MultiHeadConfig | None = None,
                 trust: TrustPolicy | None = None):
        if not heads:
            raise RakhshError("at least one head is required")
        for h in heads:
            if h.kind not in ("ordinal", "categorical", "binary"):
                raise RakhshError(f"unsupported head kind: {h.kind}")
            if h.kind == "binary" and len(h.labels) != 2:
                raise RakhshError("binary head requires exactly 2 labels")
            if len(h.labels) < 2:
                raise RakhshError("head requires >= 2 labels")
        self.name = name
        self.heads = list(heads)
        self.cfg = cfg or MultiHeadConfig()
        self.trust = trust or TrustPolicy()
        self.feat = HashedFeaturizer(self.cfg.featurizer)
        self.lock = threading.RLock()
        self.workdir: pathlib.Path | None = None

        self._slices: dict[str, slice] = {}
        off = 0
        for h in self.heads:
            self._slices[h.name] = slice(off, off + h.out_dim)
            off += h.out_dim
        self.out_dim = off
        self.net = _FusedNet(self.cfg.featurizer.dim, self.cfg.h1, self.cfg.h2, off, self.cfg.seed)
        self.temps: dict[str, float] = {h.name: 1.0 for h in self.heads}
        self.stats: dict = {"predictions": 0, "taught": 0, "train_seconds": 0.0}

        # Optional per-row INT8 views for fast sparse lookup and small disk size.
        self._w1_q: np.ndarray | None = None
        self._w1_s: np.ndarray | None = None
        self._ww_q: np.ndarray | None = None
        self._ww_s: np.ndarray | None = None

        # Episodic runtime overrides in normalized h2 space (zero forgetting on teach).
        self._ov_vecs = np.zeros((0, self.cfg.h2), np.float32)
        self._ov_labels: list[dict[str, str]] = []
        self._ov_trust = np.zeros(0, np.float32)

    def _encode_item(self, item) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(item, str):
            return self.feat.sparse_input(item)
        return self.feat.sparse_input(item.get("text", ""), item.get("role"), item.get("prev_text"))

    def _w1_rows(self, idx: np.ndarray) -> np.ndarray:
        if self._w1_q is not None and self._w1_s is not None:
            return self._w1_q[idx].astype(np.float32) * self._w1_s[idx, None]
        return self.net.l1.W.data[idx]

    def _ww_rows(self, idx: np.ndarray) -> np.ndarray:
        if self._ww_q is not None and self._ww_s is not None:
            return self._ww_q[idx].astype(np.float32) * self._ww_s[idx, None]
        return self.net.wide.W.data[idx]

    def _forward_sparse_one(self, idx: np.ndarray, val: np.ndarray):
        b1 = self.net.l1.b.data
        if len(idx):
            z1 = (val @ self._w1_rows(idx)) + b1
            zw = val @ self._ww_rows(idx)
        else:
            z1 = b1.copy()
            zw = np.zeros(self.out_dim, np.float32)
        m = z1.mean()
        diff = z1 - m
        inv = 1.0 / np.sqrt((diff * diff).mean() + self.net.ln.eps)
        xhat = diff * inv
        ln1 = xhat * self.net.ln.gamma.data + self.net.ln.beta.data
        s1 = _sigmoid(ln1)
        h1 = ln1 * s1
        z2 = h1 @ self.net.l2.W.data + self.net.l2.b.data
        s2 = _sigmoid(z2)
        h2 = z2 * s2
        logits = h2 @ self.net.heads.W.data + self.net.heads.b.data + zw
        cache = (xhat, inv, s1, h1, s2, h2)
        return logits, h2, cache

    def _forward_sparse_batch(self, rows: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        W1 = unpack_int8(self._w1_q, self._w1_s, axis=1) if (self._w1_q is not None and self._w1_s is not None) else self.net.l1.W.data
        WW = unpack_int8(self._ww_q, self._ww_s, axis=1) if (self._ww_q is not None and self._ww_s is not None) else self.net.wide.W.data
        out_z, out_h2 = [], []
        for s in range(0, len(rows), 512):
            chunk = rows[s:s + 512]
            X = self.feat.densify(chunk)
            z1 = X @ W1 + self.net.l1.b.data
            h1 = _silu_np(self.net.ln.np(z1))
            h2 = _silu_np(self.net.l2.np(h1))
            out_h2.append(h2)
            out_z.append(self.net.heads.np(h2) + X @ WW)
        return np.concatenate(out_z, axis=0), np.concatenate(out_h2, axis=0)

    def _attribute_words(self, text: str, head_name: str, target_idx: int, cache, top: int = 5) -> list[list]:
        """Single-pass gradient*input attribution onto words (sub-ms, no re-featurization)."""
        wf = self.feat.word_features(text)
        if not wf:
            return []
        xhat, inv, s1, h1, s2, h2 = cache
        spec = next(h for h in self.heads if h.name == head_name)
        sl = self._slices[head_name]
        g_z = np.zeros(self.out_dim, np.float32)
        if spec.kind == "binary":
            g_z[sl.start] = 1.0 if target_idx == 1 else -1.0
        elif spec.kind == "ordinal":
            if target_idx == 0:
                g_z[sl.start] = 1.0
            elif target_idx == len(spec.labels) - 1:
                g_z[sl] = -1.0
            else:
                g_z[sl.start:sl.start + target_idx] = -1.0
                g_z[sl.start + target_idx] = 1.0
        else:
            g_z[sl] = -1.0 / len(spec.labels)
            g_z[sl.start + target_idx] += 1.0

        g_h2 = self.net.heads.W.data @ g_z
        g_z2 = g_h2 * (s2 + h2 * (1.0 - s2))
        g_h1 = self.net.l2.W.data @ g_z2
        g_ln1 = g_h1 * (s1 + h1 * (1.0 - s1))
        dx = g_ln1 * self.net.ln.gamma.data
        g_z1 = inv * (dx - dx.mean() - xhat * (dx * xhat).mean())

        uniq_buckets = sorted({b for _, pairs in wf for b, _ in pairs})
        if not uniq_buckets:
            return []
        b_arr = np.array(uniq_buckets, dtype=np.int64)
        sens = (self._w1_rows(b_arr) @ g_z1) + (self._ww_rows(b_arr) @ g_z)
        b_score = {b: float(s) for b, s in zip(uniq_buckets, sens)}

        scored = []
        for word, pairs in wf:
            sc = sum(w * b_score[b] for b, w in pairs)
            if sc > 0.01:
                scored.append((word, sc))
        scored.sort(key=lambda x: -x[1])
        total = sum(s for _, s in scored[:top]) or 1.0
        return [[w, round(s / total, 4)] for w, s in scored[:top]]

    def fit(self, inputs: list, targets: dict[str, list[str]], sample_weights: np.ndarray | None = None,
            steps: int | None = None, verbose: bool = False) -> dict[str, float]:
        t0 = time.perf_counter()
        c = self.cfg
        rows = [self._encode_item(it) for it in inputs]
        n = len(rows)
        if not n:
            raise RakhshError("empty training set")

        y_map: dict[str, np.ndarray] = {}
        w_map: dict[str, np.ndarray] = {}
        base_w = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        for h in self.heads:
            y = np.array([h.labels.index(lbl) for lbl in targets[h.name]], dtype=int)
            y_map[h.name] = y
            if h.kind == "binary":
                w_map[h.name] = base_w.copy()
            else:
                freq = np.bincount(y, minlength=len(h.labels)).astype(np.float64)
                w_map[h.name] = base_w / np.maximum(freq[y], 1.0)

        self._w1_q = self._w1_s = self._ww_q = self._ww_s = None
        rng = np.random.default_rng(c.seed)
        n_steps = steps or c.steps
        bs = min(c.batch_size, n)
        opt = Adam(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)

        for it in range(n_steps):
            opt.lr = c.lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * it / max(1, n_steps))))
            idx = rng.integers(n, size=bs)
            xb = self.feat.densify([rows[i] for i in idx])
            if c.input_dropout > 0:
                xb *= (rng.random(xb.shape, dtype=np.float32) > c.input_dropout) * np.float32(1.0 / (1.0 - c.input_dropout))
            hmask = None
            if c.hidden_dropout > 0:
                hmask = ((rng.random((bs, c.h1), dtype=np.float32) > c.hidden_dropout) * np.float32(1.0 / (1.0 - c.hidden_dropout)))

            z = self.net.forward(ag.Tensor(xb), drop_mask=hmask)
            total_loss = None
            for h in self.heads:
                zh = ag.slice_(z, cols=self._slices[h.name])
                yb = y_map[h.name][idx]
                wb = w_map[h.name][idx]
                if h.kind == "ordinal":
                    lh = ag.hazard_nll(zh, yb, wb)
                elif h.kind == "binary":
                    lh = ag.bce_with_logits(zh, yb, wb, pos_weight=h.pos_weight)
                else:
                    lh = ag.cross_entropy(zh, yb, wb, label_smoothing=c.label_smoothing)
                lh = ag.scale(lh, h.loss_weight)
                total_loss = lh if total_loss is None else ag.add(total_loss, lh)

            opt.zero_grad()
            total_loss.backward()
            opt.step()
            if verbose and ((it + 1) % 200 == 0 or it == 0):
                print(f"  step {it + 1:4d}/{n_steps} | loss={float(total_loss.data):.4f} | {time.perf_counter() - t0:.1f}s")

        # evaluate train accuracy per head
        z_all, _ = self._forward_sparse_batch(rows)
        accs = {}
        for h in self.heads:
            p = _head_probs(z_all[:, self._slices[h.name]], h.kind, self.temps[h.name])
            accs[h.name] = float((p.argmax(1) == y_map[h.name]).mean())
        self.stats["train_seconds"] = round(time.perf_counter() - t0, 2)
        self.stats["train_acc"] = accs
        return accs

    def calibrate(self, val_inputs: list, val_targets: dict[str, list[str]]) -> dict[str, float]:
        """Fit one scalar temperature per head on validation NLL."""
        rows = [self._encode_item(it) for it in val_inputs]
        z_all, _ = self._forward_sparse_batch(rows)
        grid = np.geomspace(0.35, 3.5, 45)
        for h in self.heads:
            zh = z_all[:, self._slices[h.name]]
            y = np.array([h.labels.index(lbl) for lbl in val_targets[h.name]], dtype=int)
            best_t = float(min(grid, key=lambda t: _head_nll(zh, y, h.kind, float(t))))
            # local refinement around best grid point
            fine = np.linspace(max(0.25, best_t * 0.8), best_t * 1.25, 25)
            best_t = float(min(fine, key=lambda t: _head_nll(zh, y, h.kind, float(t))))
            self.temps[h.name] = round(best_t, 4)
        return dict(self.temps)

    def _format_head(self, h: HeadSpec, p: np.ndarray, ov_label: str | None = None) -> dict:
        if ov_label is not None and ov_label in h.labels:
            j = h.labels.index(ov_label)
            p = np.full(len(h.labels), 0.04 / max(1, len(h.labels) - 1), dtype=np.float64)
            p[j] = 0.96
        j = int(p.argmax())
        conf = float(p[j])
        abstained = conf < h.abstain_below
        label = h.labels[j]
        if abstained and h.kind == "ordinal":
            k = int(np.searchsorted(np.cumsum(p), 0.8))
            label = h.labels[min(max(j, k), len(p) - 1)]
        return {
            "label": label,
            "abstained": abstained,
            "confidence": round(conf, 4),
            "probs": {lbl: round(float(v), 4) for lbl, v in zip(h.labels, p)},
            "_idx": j,
        }

    def _check_override(self, vec: np.ndarray) -> dict[str, str] | None:
        if not len(self._ov_trust):
            return None
        sims = self._ov_vecs @ vec
        j = int(sims.argmax())
        if sims[j] >= 0.90 and self._ov_trust[j] >= 1.0 - 1e-9:
            return self._ov_labels[j]
        return None

    def predict(self, text: str, role: str | None = None, prev_text: str | None = None,
                explain_head: str | None = None) -> dict:
        with self.lock:
            t0 = time.perf_counter()
            idx, val = self.feat.sparse_input(text, role=role, prev_text=prev_text)
            logits, h2, cache = self._forward_sparse_one(idx, val)
            vec = (h2 / (np.linalg.norm(h2) + 1e-8)).astype(np.float32)
            ov = self._check_override(vec)
            res_heads = {}
            for h in self.heads:
                zh = logits[None, self._slices[h.name]]
                p = _head_probs(zh, h.kind, self.temps[h.name])[0]
                res_heads[h.name] = self._format_head(h, p, ov.get(h.name) if ov else None)
            evidence = []
            if explain_head and explain_head in res_heads:
                evidence = self._attribute_words(text, explain_head, res_heads[explain_head]["_idx"], cache)
            for d in res_heads.values():
                d.pop("_idx", None)
            self.stats["predictions"] += 1
            return {
                "heads": res_heads,
                "evidence": evidence,
                "vec": vec,
                "ms": round((time.perf_counter() - t0) * 1e3, 3),
            }

    def predict_batch(self, inputs: list) -> list[dict]:
        with self.lock:
            if not inputs:
                return []
            rows = [self._encode_item(it) for it in inputs]
            z_all, h2_all = self._forward_sparse_batch(rows)
            norms = np.linalg.norm(h2_all, axis=1, keepdims=True) + 1e-8
            vecs = (h2_all / norms).astype(np.float32)
            probs_map = {
                h.name: _head_probs(z_all[:, self._slices[h.name]], h.kind, self.temps[h.name])
                for h in self.heads
            }
            out = []
            for i in range(len(rows)):
                ov = self._check_override(vecs[i])
                res_heads = {}
                for h in self.heads:
                    d = self._format_head(h, probs_map[h.name][i], ov.get(h.name) if ov else None)
                    d.pop("_idx", None)
                    res_heads[h.name] = d
                out.append({"heads": res_heads, "vec": vecs[i]})
            return out

    def teach(self, text: str, labels: dict[str, str], role: str | None = None,
              prev_text: str | None = None, actor: str = "human") -> dict:
        trust = self.trust.of(actor)
        valid = {h.name: h for h in self.heads}
        clean = {}
        for k, v in labels.items():
            if k not in valid or v not in valid[k].labels:
                raise RakhshError(f"invalid override {k}={v!r}")
            clean[k] = v
        with self.lock:
            idx, val = self.feat.sparse_input(text, role=role, prev_text=prev_text)
            _, h2, _ = self._forward_sparse_one(idx, val)
            vec = (h2 / (np.linalg.norm(h2) + 1e-8)).astype(np.float32)
            self._ov_vecs = vec[None] if not len(self._ov_vecs) else np.vstack([self._ov_vecs, vec[None]])
            self._ov_labels.append(clean)
            self._ov_trust = np.array([trust], np.float32) if not len(self._ov_trust) else np.append(self._ov_trust, trust)
            self.stats["taught"] += 1
        if self.workdir is not None:
            self.save(self.workdir)
        return {"ok": True, "trust": trust, "overrides": len(self._ov_labels)}

    def save(self, directory: str | pathlib.Path, quantize_int8: bool = True) -> None:
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with self.lock:
            meta = {
                "format": 2,
                "name": self.name,
                "config": to_dict(self.cfg),
                "heads": [asdict(h) for h in self.heads],
                "temps": self.temps,
                "stats": self.stats,
                "quantized_int8": bool(quantize_int8),
                "overrides": self._ov_labels,
            }
            tmp = d / "model.json.tmp"
            tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, d / "model.json")

            sd = {}
            for k, v in self.net.state_dict().items():
                if k == "l1.W":
                    if quantize_int8:
                        q, s = (self._w1_q, self._w1_s) if self._w1_q is not None else pack_int8(v, axis=1)
                        sd["l1.W_q"] = q; sd["l1.W_s"] = s
                    else:
                        sd[k] = unpack_int8(self._w1_q, self._w1_s, axis=1) if self._w1_q is not None else v.astype(np.float32)
                elif k == "wide.W":
                    if quantize_int8:
                        q, s = (self._ww_q, self._ww_s) if self._ww_q is not None else pack_int8(v, axis=1)
                        sd["wide.W_q"] = q; sd["wide.W_s"] = s
                    else:
                        sd[k] = unpack_int8(self._ww_q, self._ww_s, axis=1) if self._ww_q is not None else v.astype(np.float32)
                elif k != "wide.b":
                    sd[k] = v.astype(np.float32)
            if len(self._ov_trust):
                sd["_ov_vecs"] = self._ov_vecs.astype(np.float32)
                sd["_ov_trust"] = self._ov_trust.astype(np.float32)
            t2 = d / "weights.tmp.npz"
            np.savez_compressed(t2, **sd)
            os.replace(t2, d / "weights.npz")

    @classmethod
    def load(cls, directory: str | pathlib.Path, trust: TrustPolicy | None = None) -> "MultiHeadDecider":
        d = pathlib.Path(directory)
        meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        heads = [HeadSpec(**h) for h in meta["heads"]]
        cfg = from_dict(MultiHeadConfig, meta["config"])
        o = cls(meta["name"], heads, cfg=cfg, trust=trust)
        o.temps.update(meta.get("temps", {}))
        o.stats.update(meta.get("stats", {}))
        o._ov_labels = list(meta.get("overrides", []))
        o.workdir = d
        with np.load(d / "weights.npz") as z:
            files = set(z.files)
            if "l1.W_q" in files:
                o._w1_q = z["l1.W_q"].astype(np.int8); o._w1_s = z["l1.W_s"].astype(np.float32)
            else:
                o.net.l1.W.data = z["l1.W"].astype(np.float32)
            if "wide.W_q" in files:
                o._ww_q = z["wide.W_q"].astype(np.int8); o._ww_s = z["wide.W_s"].astype(np.float32)
            elif "wide.W" in files:
                o.net.wide.W.data = z["wide.W"].astype(np.float32)
            else:
                o.net.wide.W.data[:] = 0.0
            for k in ("l1.b", "ln.gamma", "ln.beta", "l2.W", "l2.b", "heads.W", "heads.b"):
                if k in files:
                    parts = k.split(".")
                    getattr(getattr(o.net, parts[0]), parts[1]).data = z[k].astype(np.float32)
            if "_ov_vecs" in files:
                o._ov_vecs = z["_ov_vecs"].astype(np.float32)
                o._ov_trust = z["_ov_trust"].astype(np.float32)
        return o

    def export_js(self, path: str | pathlib.Path) -> pathlib.Path:
        """Export a self-contained JSON bundle (base64 int8 W1/wide + float32 small layers) for JS/TS."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            q1, s1 = (self._w1_q, self._w1_s) if self._w1_q is not None else pack_int8(self.net.l1.W.data, axis=1)
            qw, sw = (self._ww_q, self._ww_s) if self._ww_q is not None else pack_int8(self.net.wide.W.data, axis=1)
            b64 = lambda arr: base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")
            bundle = {
                "format": 2,
                "name": self.name,
                "featurizer": to_dict(self.cfg.featurizer),
                "h1": self.cfg.h1,
                "h2": self.cfg.h2,
                "heads": [asdict(h) for h in self.heads],
                "temps": self.temps,
                "weights": {
                    "l1_W_q_i8": b64(q1.astype(np.int8)),
                    "l1_W_s_f32": b64(s1.astype(np.float32)),
                    "wide_W_q_i8": b64(qw.astype(np.int8)),
                    "wide_W_s_f32": b64(sw.astype(np.float32)),
                    "l1_b_f32": b64(self.net.l1.b.data.astype(np.float32)),
                    "ln_g_f32": b64(self.net.ln.gamma.data.astype(np.float32)),
                    "ln_b_f32": b64(self.net.ln.beta.data.astype(np.float32)),
                    "l2_W_f32": b64(self.net.l2.W.data.astype(np.float32)),
                    "l2_b_f32": b64(self.net.l2.b.data.astype(np.float32)),
                    "heads_W_f32": b64(self.net.heads.W.data.astype(np.float32)),
                    "heads_b_f32": b64(self.net.heads.b.data.astype(np.float32)),
                },
            }
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, p)
        return p

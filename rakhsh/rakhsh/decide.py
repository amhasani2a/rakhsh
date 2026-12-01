"""Decider – a general, few-shot, explainable *decision layer* (the 'hodhod' of Rakhsh).

An agent (or a human) defines labels and teaches with examples; the decider answers in a
single forward pass with a hard decision, a confidence, an abstain flag and word-level evidence.

Modes
  * ``categorical`` – labels are alternatives (e.g. tools: search / calculator / email).
  * ``ordinal``     – labels are an escalation ladder (e.g. no-llm < small-llm < large-llm);
                      trained as a discrete hazard, so when unsure it *escalates*, never under-shoots.

Learning is two-speed: every example becomes an episodic prototype immediately (instant
recall), and a small network is refit with a few gradient steps (generalisation).

Typical teacher–student loop::

    d = registry.decider("llm-router")
    r = d.decide(prompt)
    if r["abstained"]:                    # student unsure → ask the expensive teacher
        label = big_llm_choose(prompt)
        d.teach([{"text": prompt, "label": label}], actor="agent:teacher")
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
import time

import numpy as np

from .config import DeciderConfig, TrustPolicy, from_dict, to_dict
from .core import autograd as ag
from .core.nn import Adam, Linear, Module
from .core.text import HashedFeaturizer, tokenize
from .errors import RakhshError


class _Net(Module):
    def __init__(self, f, h, out, seed):
        rng = np.random.default_rng(seed)
        self.l1 = Linear(f, h, rng); self.l2 = Linear(h, out, rng)

    def forward(self, x):
        return self.l2(ag.tanh(self.l1(x)))

    def hidden(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(self.l1.np(x))

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.l2.np(self.hidden(x))


class Decider:
    def __init__(self, name: str, labels: list[str], mode: str = "categorical", description: str = "",
                 cfg: DeciderConfig | None = None, trust: TrustPolicy | None = None, on_event=None):
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise RakhshError("a decider needs >= 2 distinct labels")
        if mode not in ("categorical", "ordinal"):
            raise RakhshError("mode must be 'categorical' or 'ordinal'")
        self.name, self.labels, self.mode, self.description = name, list(labels), mode, description
        self.cfg = cfg or DeciderConfig(); self.trust = trust or TrustPolicy()
        self.on_event = on_event or (lambda **kw: None)
        self.feat = HashedFeaturizer(self.cfg.featurizer)
        L = len(labels)
        self.net = _Net(self.cfg.featurizer.dim, self.cfg.hidden, L if mode == "categorical" else L - 1, self.cfg.seed)
        self.examples: list[dict] = []
        self.lock = threading.RLock()
        self.workdir: pathlib.Path | None = None
        self.stats = {"decisions": 0, "abstained": 0, "taught": 0, "fit_acc": None}
        self._protos = np.zeros((0, self.cfg.hidden), np.float32); self._proto_y = np.zeros(0, int)
        self._proto_w = np.zeros(0)
        self._pretrained = False

    def _ready(self) -> bool:
        return bool(self.examples or self._pretrained or len(self._proto_y))

    def _cap_protos(self, H: np.ndarray, y: np.ndarray, w: np.ndarray):
        cap = self.cfg.max_protos
        if not cap or len(H) <= cap:
            return H.astype(np.float32), y.astype(int), w.astype(np.float32)
        rng = np.random.default_rng(self.cfg.seed)
        L = len(self.labels); per = max(2, cap // L)
        ps, ys, ws = [], [], []
        for c in range(L):
            idx = np.nonzero(y == c)[0]
            if not len(idx):
                continue
            # always keep class centroid + diverse subset so large datasets stay sub-ms
            cent = H[idx].mean(0); cent /= np.linalg.norm(cent) + 1e-8
            ps.append(cent[None]); ys.append(np.array([c])); ws.append(np.array([float(w[idx].mean())]))
            take = min(len(idx), per - 1)
            if take > 0:
                pick = rng.choice(idx, size=take, replace=False)
                ps.append(H[pick]); ys.append(y[pick]); ws.append(w[pick])
        return np.vstack(ps).astype(np.float32), np.concatenate(ys).astype(int), np.concatenate(ws).astype(np.float32)

    # ------------------------------------------------------------------ learning
    def teach(self, examples: list[dict], actor: str = "human", refit: bool = True) -> dict:
        """examples: [{"text": ..., "label": ...}, ...]. Weighted by the actor's trust."""
        trust = self.trust.of(actor); added = 0; new_items = []
        with self.lock:
            for e in examples:
                if e["label"] not in self.labels:
                    raise RakhshError(f"unknown label {e['label']!r}; labels = {self.labels}")
                if not str(e.get("text", "")).strip():
                    continue
                item = {"text": str(e["text"]), "label": e["label"], "w": trust, "actor": actor, "t": time.time()}
                self.examples.append(item); new_items.append(item); added += 1
            self.stats["taught"] += added
            if self._pretrained and new_items:
                # zero-forgetting episodic adaptation on top of a compact pretrained net
                X = self.feat([e["text"] for e in new_items])
                H = self.net.hidden(X); H = (H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
                ny = np.array([self.labels.index(e["label"]) for e in new_items], int)
                nw = np.array([1.0 + e["w"] for e in new_items], np.float32)  # >1 marks explicit runtime override
                self._protos = H if not len(self._protos) else np.vstack([self._protos, H])
                self._proto_y = ny if not len(self._proto_y) else np.concatenate([self._proto_y, ny])
                self._proto_w = nw if not len(self._proto_w) else np.concatenate([self._proto_w, nw])
                acc = self.stats.get("fit_acc")
            else:
                acc = self.fit(self.cfg.online_steps if self.stats.get("fit_acc") is not None else self.cfg.fit_steps) if refit else None
        self.on_event(decider=self.name, actor=actor, action="teach", n=added, trust=trust)
        self.save()
        return {"ok": True, "added": added, "total": len(self.examples), "trust": trust, "fit_acc": acc}

    def fit(self, steps: int | None = None) -> float | None:
        with self.lock:
            if not self.examples:
                return None
            X = self.feat([e["text"] for e in self.examples])
            y = np.array([self.labels.index(e["label"]) for e in self.examples])
            w = np.array([e["w"] for e in self.examples], float)
            if self.cfg.class_balance:
                freq = np.bincount(y, minlength=len(self.labels)).astype(float)
                w = w / np.maximum(freq[y], 1.0)
            n = len(X); bs = self.cfg.batch_size; n_steps = steps or self.cfg.fit_steps
            rng = np.random.default_rng(self.cfg.seed)
            opt = Adam(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
            use_mb = bs > 0 and n > bs
            drop = self.cfg.input_dropout
            for it in range(n_steps):
                if use_mb:
                    opt.lr = self.cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * it / max(1, n_steps))))
                    idx = rng.integers(n, size=bs)
                    xb, yb, wb = X[idx], y[idx], w[idx]
                else:
                    xb, yb, wb = X, y, w
                if drop > 0:
                    xb = xb * ((rng.random(xb.shape, dtype=np.float32) > drop) * np.float32(1.0 / (1.0 - drop)))
                z = self.net.forward(ag.Tensor(xb))
                loss = ag.cross_entropy(z, yb, wb) if self.mode == "categorical" else ag.hazard_nll(z, yb, wb)
                opt.zero_grad(); loss.backward(); opt.step()
            H = self.net.hidden(X)
            H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
            raw_w = np.array([e["w"] for e in self.examples], float)
            self._protos, self._proto_y, self._proto_w = self._cap_protos(H, y, raw_w)
            acc = float((self._probs(X).argmax(1) == y).mean()); self.stats["fit_acc"] = acc
            return acc

    # ------------------------------------------------------------------ inference
    def _net_probs(self, X):
        z = self.net.logits(X)
        if self.mode == "categorical":
            z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
        h = 1 / (1 + np.exp(-np.clip(z, -40.0, 40.0)))
        surv = np.cumprod(np.concatenate([np.ones((len(h), 1)), 1 - h], 1), 1)
        return np.concatenate([h * surv[:, :-1], surv[:, -1:]], 1)

    def _probs(self, X):
        p = self._net_probs(X)
        if not len(self._proto_y) or (self.cfg.proto_weight == 0 and not (self._proto_w > 1.0).any()):
            return p
        H = self.net.hidden(X); H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
        sims = H @ self._protos.T                                      # (B, n_protos)
        L = len(self.labels); best = np.full((len(X), L), -1.0)
        for c in range(L):
            m = self._proto_y == c
            if m.any():
                best[:, c] = (sims[:, m] * np.minimum(1, self._proto_w[m])[None]).max(1)
        z = best / self.cfg.proto_temperature; z -= z.max(1, keepdims=True)
        pp = np.exp(z) * (best > -1); pp /= pp.sum(1, keepdims=True) + 1e-12
        wgt = self.cfg.proto_weight * (best.max(1, keepdims=True) > 0.5).astype(float)
        ov = self._proto_w > 1.0
        if ov.any():
            ov_sims = sims[:, ov]
            ov_best = ov_sims.max(1, keepdims=True)
            hit = ov_best >= 0.90
            if hit.any():
                ov_y = self._proto_y[ov][ov_sims.argmax(1)]
                oh = np.eye(L, dtype=float)[ov_y]
                pp = np.where(hit, oh, pp)
                wgt = np.where(hit, 0.92, wgt)
        return (1 - wgt) * p + wgt * pp

    def _format_decision(self, p: np.ndarray):
        j = int(p.argmax()); conf = float(p[j])
        abstained = conf < self.cfg.abstain_below
        label = self.labels[j]
        if abstained and self.mode == "ordinal":            # safe escalation when unsure:
            k = int(np.searchsorted(np.cumsum(p), 0.8))      # smallest level covering 80% mass
            label = self.labels[min(max(j, k), len(p) - 1)]
        return j, label, conf, abstained

    def decide(self, text: str, explain: bool = True) -> dict:
        with self.lock:
            t0 = time.perf_counter()
            if not self._ready():
                return {"label": None, "abstained": True, "confidence": 0.0, "reason": "no examples yet – teach me",
                        "probs": {l: 1 / len(self.labels) for l in self.labels}, "evidence": []}
            p = self._probs(self.feat([text]))[0]
            j, label, conf, abstained = self._format_decision(p)
            ev = self._evidence(text, j) if explain else []
            self.stats["decisions"] += 1; self.stats["abstained"] += int(abstained)
            return {"label": label, "abstained": abstained, "confidence": round(conf, 4),
                    "probs": {l: round(float(x), 4) for l, x in zip(self.labels, p)},
                    "evidence": ev, "ms": round((time.perf_counter() - t0) * 1e3, 3)}

    def decide_batch(self, texts: list[str]) -> list[dict]:
        with self.lock:
            if not self._ready() or not texts:
                return []
            P = self._probs(self.feat(texts))
            out = []
            for p in P:
                _, label, conf, abstained = self._format_decision(p)
                out.append({"label": label, "abstained": abstained, "confidence": round(conf, 4),
                            "probs": {l: round(float(x), 4) for l, x in zip(self.labels, p)}})
            return out

    def _evidence(self, text: str, j: int, top: int = 5) -> list[list]:
        """Occlusion attribution: how much does removing each word lower P(decision)?"""
        words = tokenize(text)
        if not words:
            return []
        uniq = list(dict.fromkeys(words))[:40]
        variants = [" ".join(w for w in words if w != u) for u in uniq]
        base = self._probs(self.feat([text]))[0, j]
        drop = base - self._probs(self.feat(variants))[:, j]
        order = np.argsort(-drop)[:top]
        return [[uniq[i], round(float(drop[i]), 4)] for i in order if drop[i] > 0.005]

    # ------------------------------------------------------------------ persistence
    def info(self) -> dict:
        with self.lock:
            counts = {l: sum(e["label"] == l for e in self.examples) for l in self.labels}
            return {"name": self.name, "labels": self.labels, "mode": self.mode, "description": self.description,
                    "examples": len(self.examples), "protos": len(self._proto_y), "pretrained": self._pretrained,
                    "per_label": counts, "stats": dict(self.stats)}

    def save(self, include_examples: bool = True, quantize_f16: bool = False):
        if self.workdir is None:
            return
        with self.lock:
            d = self.workdir; d.mkdir(parents=True, exist_ok=True)
            pretrained = self._pretrained or (not include_examples and len(self._proto_y) > 0)
            meta = {"format": 1, "name": self.name, "labels": self.labels, "mode": self.mode,
                    "description": self.description, "config": to_dict(self.cfg), "stats": self.stats,
                    "pretrained": pretrained, "examples": self.examples if include_examples else []}
            tmp = d / "decider.json.tmp"; tmp.write_text(json.dumps(meta, ensure_ascii=False), "utf-8"); os.replace(tmp, d / "decider.json")
            sd = {k: (v.astype(np.float16) if quantize_f16 else v) for k, v in self.net.state_dict().items()}
            if len(self._proto_y):
                sd["_protos"] = self._protos.astype(np.float16 if quantize_f16 else np.float32)
                sd["_proto_y"] = self._proto_y.astype(np.int32)
                sd["_proto_w"] = self._proto_w.astype(np.float32)
            t2 = d / "net.tmp.npz"; np.savez_compressed(t2, **sd); os.replace(t2, d / "net.npz")

    @classmethod
    def load(cls, directory, **kw) -> "Decider":
        d = pathlib.Path(directory); meta = json.loads((d / "decider.json").read_text("utf-8"))
        o = cls(meta["name"], meta["labels"], meta["mode"], meta.get("description", ""),
                from_dict(DeciderConfig, meta["config"]), **kw)
        o.examples = meta.get("examples", []); o.stats.update(meta["stats"]); o.workdir = d
        o._pretrained = bool(meta.get("pretrained", False))
        has_saved_protos = False
        if (d / "net.npz").exists():
            with np.load(d / "net.npz") as z:
                net_sd = {k: z[k] for k in z.files if not k.startswith("_")}
                o.net.load_state_dict(net_sd)
                if "_protos" in z.files:
                    o._protos = z["_protos"].astype(np.float32)
                    o._proto_y = z["_proto_y"].astype(int)
                    o._proto_w = z["_proto_w"].astype(np.float32)
                    has_saved_protos = True
        if o.examples and not has_saved_protos:
            X = o.feat([e["text"] for e in o.examples]); H = o.net.hidden(X)
            H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
            y = np.array([o.labels.index(e["label"]) for e in o.examples])
            w = np.array([e["w"] for e in o.examples], float)
            o._protos, o._proto_y, o._proto_w = o._cap_protos(H, y, w)
        return o

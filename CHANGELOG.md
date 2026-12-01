# Changelog

## 1.2.0
* Added `MultiHeadDecider`: single-forward Wide & Deep trunk (`Linear -> LayerNorm -> SiLU -> Linear -> SiLU` plus sparse linear skip) with arbitrary `ordinal`, `categorical`, and `binary` heads, per-row INT8 quantization, temperature calibration, single-pass word attribution, episodic `teach()` overrides, and JSON/base64 JS export.
* Added `silu`, `layer_norm`, `bce_with_logits`, and `label_smoothing` in `core/autograd.py` and `LayerNorm` / `pack_int8` in `core/nn.py`.
* `HashedFeaturizer`: optional `structural` mode (elongation collapse + punctuation/URL/path/trace/code meta-tokens) and `sparse_input(text, role, prev_text)` for speaker and previous-turn context.

## 1.1.0
* `HashedFeaturizer`: optional word bigrams (`use_bigrams`) and signed feature hashing (`signed_hash`) to reduce hash collisions and preserve short-phrase negation.
* `Decider`: mini-batch training with cosine LR decay, input dropout, class-balanced weighting, `decide_batch()`, capped prototypes, compact float16 checkpoints (`save(include_examples=False, quantize_f16=True)`), and zero-forgetting episodic `teach()` overrides on pretrained models.
* Fixed per-sample prototype gating in `Decider._probs` and sigmoid overflow clipping in hazard heads.
* Fixed `load_sqlite` temp-file locking error on Windows and added `where = ["rakhsh"]` in `pyproject.toml`.

## 1.0.0 — Rakhsh
* Renamed and re-engineered from the *Reflex-based Search Agent* research prototype.
* Layered package: `core` (pure math) · `ingest` · `brain` · `decide` · `registry` · `storage` · `adapters`.
* MCP server (stdio + Streamable HTTP) with tools, resources and prompts; verified with the official MCP SDK.
* REST API + multi-brain web UI; token auth, Origin check, directory allow-list.
* `Decider`: few-shot categorical/ordinal micro decision layer with abstention and evidence.
* Trust-aware collaborative learning (human / agents), audit log, snapshots, pickle-free storage.
* 37 tests; reproducible benchmark (`rakhsh bench`); 10-session course in Persian.

## 0.x — Reflex Search / ReflexBrain (research)
* Single-forward fused heads (dense + sparse spikes + hazard gate), Persian film benchmark, universal ingestion,
  Hebbian + episodic plasticity, sleep consolidation, local chat UI.

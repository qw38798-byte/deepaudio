# Modulation

Modulation blocks condition hidden states with an external prompt/condition tensor.

Available modules:
- `FiLM`: feature-wise affine modulation.
- `HyperModulation`: router-driven dynamic linear modulation.
- `AdaNorm`: adaptive normalization (AdaLN-style transform).

## AdaNorm

`AdaNorm` implements:

```text
h_norm = Norm(hidden_state, elementwise_affine=False)
scale, shift[, gate] = Proj(prompt)
output = h_norm * (1 + scale) + shift
```

Notes:
- This is per-sub-layer adaptive normalization, which matches a modular AdaLN design.
- Zero-init on projection makes the module start close to identity.
- `gate` is optionally returned but not applied inside `AdaNorm`; caller applies it on the residual branch if needed.

### Constructor

```python
AdaNorm(
    hidden_size: int,
    norm_type: NORM = NORM.LAYER,
    use_attention: bool = False,
    return_gate: bool = False,
    **attn_kwargs,
)
```

Arguments:
- `hidden_size`: hidden dimension.
- `norm_type`: normalization type for `Norm(...)`.
- `use_attention`: whether to align prompt to hidden sequence via cross-attention.
- `return_gate`: if `True`, projection outputs `(scale, shift, gate)`, else `(scale, shift)`.
- `attn_kwargs`: forwarded to internal alignment attention blocks.

### Forward

```python
modulated, gate = adanorm(hidden_state, prompt)
```

Input shapes:
- `hidden_state`: `(B, T, D)`
- `prompt`:
  - `(B, D)` or
  - `(B, Tp, D)`

Alignment behavior:
- `use_attention=False`: prompt is pooled/broadcast to `(B, 1, D)`.
- `use_attention=True`: prompt is aligned to `(B, T, D)` via internal cross-attention.

Returns:
- `modulated`: `(B, T, D)`
- `gate`: `None` or `(B, T, D)` depending on `return_gate`.

## Recommended Usage Pattern

For a Transformer sub-layer with residual:

```python
x_mod, gate = adanorm(x, cond)
y = sublayer(x_mod)
if gate is not None:
    y = y * gate
x = x + y
```

If you want bounded gate, apply it outside, e.g. `torch.sigmoid(gate)` or `torch.tanh(gate)`.


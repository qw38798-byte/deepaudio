# HyperConnection

`HyperConnection` is a residual-link replacement wrapper.
It wraps a sub-layer and controls how residual states are updated.

## Design Intent

- Replace plain residual update `x <- x + f(x)` with a learnable routing update.
- Keep compatibility with standard residual behavior in the degenerate case.
- Allow flexible state-update paths when multiple HC streams are enabled.

## Expansion Rate Semantics

- Conceptually, `expansion_rate = 1` is equivalent to plain residual:
  `expand -> wrapper -> reduce` behaves like `x + residual`.
- In current implementation, `expansion_rate=1` is disallowed by validation.
  Use `expansion_rate=None` for the trivial residual path.
- `expansion_rate > 1` enables HC routing across multiple streams.

## Important Contract (Residual-Only Module)

When `expansion_rate > 1`, the wrapped `module` should output a **residual branch value**, not a fully updated hidden state.

Expected pattern:

```python
residual = module(layer_input, ...)
output = merge(base_state, residual)
```

Not recommended:

```python
updated = layer_input + residual
output = merge(base_state, updated)  # double-add semantics
```

If the wrapped module already contains an internal residual add, HC merge semantics will be incorrect (typically over-counting residual updates).

## API Summary

Main constructor:

```python
HyperConnection(
    module,
    expansion_rate,
    dynamic=False,
    hidden_size=None,
    manifold_constrained=True,
    norm_type=NORM.RMS,
    prenorm=None,
)
```

Forward:

```python
y = hc(
    x,
    *args,
    scale=None,   # optional external affine scale for prenorm output
    shift=None,   # optional external affine shift for prenorm output
    gate=None,    # None / 1 means identity gate
    **kwargs,
)
```

Utilities:

- `HyperConnection.expand(x, n)`: `(b, ...) -> (b*n, ...)`
- `HyperConnection.reduce(x, n)`: `(b*n, ..., c) -> (b, ..., c)` with mean over streams

## Practical Notes

- If you pass external `scale/shift`, `prenorm` must be parameter-free (no internal affine).
- Default `gate=None` is identity and avoids unnecessary multiply.
- For legacy residual behavior, prefer `expansion_rate=None`.

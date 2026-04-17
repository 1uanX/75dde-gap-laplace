# DDE Alignment Notes

This note records the exact DDE preprocessing now used by the paper
reproduction code.

## Source of truth

The implementation is aligned to the user's verified DDE pipeline in:

- `E:\alwayskeep\bi-mamba+hdbscan\mamba_system\dde_preprocess.py`

## Processing steps

1. Input shape is `(N, 5)`.
2. Column 0 is converted from TOA to DTOA.
3. Each of the 5 base features is expanded by 15 transforms.
4. The expanded `(N, 75)` tensor is cleaned with `nan_to_num`.
5. Each column is min-max normalized to `[-1, 1]`.

## Transform order

1. `v`
2. `v^2`
3. `sqrt(|v|)`
4. `v^3`
5. `|v|^(1/3)`
6. `|v| + 1`
7. `log2(|v| + 1)`
8. `exp(sin(v))`
9. `ln(|v| + 1)`
10. `exp(|sin(v)|)`
11. `log10(|v| + 1)`
12. `10^(|sin(v)|)`
13. `sin(v * pi / 180)`
14. `tan(v * pi / 180)`
15. `1 / (|v| + 1)`

## Workspace implementation

The aligned implementation lives in:

- `E:\复现\pdw处理+gaf成图+软注意力\msad_pdw.py`

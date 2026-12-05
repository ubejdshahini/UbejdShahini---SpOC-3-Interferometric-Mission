# Final decision vectors

Each JSON file contains a flat numeric array; each TXT file contains the same array as a Python list written with `repr()` for round-trip precision.

The official evaluators consume the vector in six contiguous coordinate blocks, with all satellites grouped within each block:

`[dx_0..dx_(N-1), dy_0..dy_(N-1), dz_0..dz_(N-1), dvx_0..dvx_(N-1), dvy_0..dvy_(N-1), dvz_0..dvz_(N-1)]`.

For Beginner, N=5 (30 values). For DRO and Halo, N=40 (240 values). The velocities are the initial relative velocities.

DRO (40 satellites): verified score -1.9137418203450327 (3,217 weakest-epoch cells), checked 2026-12-05 with `results/official_dro_40.py`.

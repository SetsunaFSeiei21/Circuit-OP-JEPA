# LASD v_12 / v_13: LayerNorm without Hyper-Connections

These variants complete the no-HC / with-post-fusion-normalization ablation.
Their exact public model IDs retain the requested underscore in `v_12` / `v_13`:

| Model | OP predictor | Performance model |
| --- | --- | --- |
| `lasd_graph_layer_headwise_detach_pin_v_12` | Ordinary device OP predictor, pretrained then frozen | v7 multi-order LASD + post-residual LayerNorm; no HC |
| `lasd_graph_layer_headwise_detach_pin_v_13` | Device-level v7 multi-order LASD + post-residual LayerNorm, pretrained then frozen | Same no-HC LASD + LayerNorm as v_12 |

v_12 compares directly with v7 to isolate post-fusion LayerNorm, and with v9
to isolate performance-PE HC when LayerNorm is present. v_13 compares with v10
to add normalization at both stages, and with v11 to remove HC at both stages.
Compare using matched data splits, hyperparameters, seeds and search budgets.

## Computation and gradients

Both variants preserve the v7 same-layer/same-head attention powers, local and
global score dynamics, independent per-order projections followed by summation,
and graph-then-nodewise-layer routing. All PE blocks remain ordinary blocks.
Each LASD stage adds `LayerNorm(dim, eps=1e-5, elementwise_affine=True)` **after** the
live last-PE memory is added to the score-weighted sum of detached PE memories.
Padding is zeroed after the affine normalization. The normalized memory goes
to the existing OP MLP or metric-query decoder, respectively.

The score branch and fusion-memory copies stay detached. The final PE residual,
sequential encoder chain, router and new LayerNorm remain trainable. The OP
predictor is frozen during downstream training, as for v10/v11. OP model widths,
head counts and LASD settings may differ from the downstream configuration.
No measured OP or performance labels become inference inputs.

## Configuration and replay

- Downstream architecture/routing: `model.*` and `lasd_moe_pin.*`.
- OP architecture/training: `op_predictor.model.*` / `op_predictor.training.*`.
- For v_13, OP LASD settings: `op_predictor.lasd.*`.
- The OP family for v_13 is `op_device_lasd_v_12`, with the saved stage name
  `device_op_lasd_v_12_predictor_pin`.
- `aggregation_distance` and MLP width/dropout can be searched; HC stream count
  is not an active search parameter for either new variant.
- Both search entry points retain OP-validation selection first, followed by
  downstream validation search and formal-seed training.

Architecture contracts retain the two new identities through checkpoint save,
standalone reconstruction, stage reuse, resume and summary output. Existing
model contracts are unchanged; old campaign source snapshots remain immutable.

## Entry points

Use `final_exam/single_circuit/train_lasd_moe_pin.sh` or the original
`final_exam/single_circuit_pin/train_lasd_moe_pin.sh` with
`--graph-layer-detach-v12`, `--graph-layer-detach-v13`, or
`--graph-layer-detach-v12-v13`. The first path forwards to the pin workflow;
edit its experiment settings in `single_circuit_pin/train_lasd_moe_pin.sh`.
The legacy device-only `single_circuit/train.sh` is unchanged.

For `single_circuit_search/train_single_pin.sh` and
`multi_circuit/train_multi_pin.sh`, select the exact IDs above in `MODELS`.
Both folders contain model templates and search-space JSON files for each ID.
Default model selections and the settings/grids of existing models are unchanged.

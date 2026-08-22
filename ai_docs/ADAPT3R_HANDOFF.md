# Adapt3R handoff — code, results, and an open investigation

**For Dennis.** This hands over our complete Adapt3R stack (including the newest
right-EEF-frame variant) with one explicit mission attached:

> **Adapt3R should theoretically beat DP3 here — semantics + geometry vs geometry
> alone — but in every experiment it loses. We want a thorough, independent check
> of the implementation and training setup to find out why.**

Everything below is organized around that question: what the code is, what we
measured, what we already ruled out, and a ranked suspect list with concrete tests.
Numbers cited are reproducible; job/scripts live on the cluster (paths in §7).

---

## 1. The anomaly, precisely

Same trunk, same flow-matching head, same stems, same data rows, same augment
recipe family, same val protocol — only the encoder differs. Adapt3R loses to DP3
on BOTH corpora:

| corpus | Adapt3R (best val) | DP3 (best val) | RGB reference |
|---|---|---|---|
| teleop (63 demos) | grey+D **0.1157** / colour+D **0.1224** | **0.1069** (glass 1024) | 0.0859 |
| human (135 demos) | camera-frame **0.0895** / **eef-frame 0.0840** | **0.0793–0.0841** (family of 7) | 0.0651 |

Additional shape facts:
- Adapt3R runs peak EARLY (ep150–850) then drift upward; DP3 curves are similar
  but the Adapt3R drift is stronger on teleop (0.1157→0.1286 by ep1999).
- The eef-frame re-expression helped Adapt3R (+0.0055) — the frame matters —
  but even so it doesn't reach the DP3 family.
- Colour into Adapt3R actively hurt on teleop (0.1224 vs grey 0.1157) even with
  pixel-validated colour↔depth alignment (0.43 px). Per-point colour into DP3
  (a separate xyzrgb variant) currently LEADS everything at 0.0793 — so colour
  information itself is useful; colour *through the frozen-DINO path* was not.

## 2. What is in this drop (all NVS-free, all committed here)

| file | role |
|---|---|
| `egomimic/models/adapt3r_3d_encoder.py` | the port: DINOv2/ResNet18 backbone → depth lift → FPS → NeRF pos-enc + feature concat → attention-pool to ONE token. Includes `set_batch_extrinsics()` (per-frame eef extrinsics) |
| `egomimic/models/adapt3r_3d_encoder.md` | port notes |
| `egomimic/scripts/visualize_adapt3r_3d_encoder.py` | encoder introspection tool |
| `egomimic/models/dp3_encoder.py` | the baseline that wins — for side-by-side reading (now `in_dim`-aware, 3 or 6-D points) |
| `egomimic/algo/hpt.py` | UPDATED: `depth_key_map` (RGBD assembly) + `extrinsics_key_map` (eef_T routing) |
| `egomimic/serving/egoverse_policy.py` | UPDATED: forwards depth + extrinsics keys; raises if a required `eef_T` is missing |
| configs `rby1_adapt3r_{human,human_eef,slamrect,tel_colour}.yaml` + `wb_adapt3r_*` | the four trained Adapt3R settings (model+experiment pairs) |
| `rby1_dp3_pcd1024.yaml` + `wb_dp3_human_glass.yaml` | the DP3 reference pair |

The eef-frame variant needs `obs.eef_T` (flattened 4×4 `T_eefR_rect` per row) —
present in `datasets/human_fullpp_rgbd_eef` (cluster, §7). Its production chain was
gated: VIO world-fit holdout 2.7 cm vs on-device handtracking; FK certified 0.59 mm.
**Treat the data and transforms as known-good; the investigation is the model.**

## 3. Architecture, one paragraph + the numbers that matter

RGB (224²) → frozen DINOv2 ViT-S/14 → 16×16=256 patch features (384-d) →
`rgb_proj` to 60-d. Depth (224², metres) → pinhole lift at the same 16×16 grid →
256 xyz points (camera frame, or eef frame via per-batch E). xyz → NeRF sinusoidal
pos-enc (60-d, dim/6=10 freqs, bands 2⁰…2⁹). concat(60+60) per point →
`AttentionExtractor` (learned queries) → **one 256-d token** → standard HPT stem.

Parameter reality check: trainable vision-path params ≈ **0.1 M** (rgb_proj +
attention pool; backbone frozen). DP3's encoder is ~0.3 M but consumes raw xyz.
Our HD-round "capacity law" found image policies need ~10 M trainable in the
vision path (a frozen-DINO + 10.6 M ConvNeck passed hardware gates; 1.1 M LoRA
failed). Adapt3R is running at 1% of that budget.

## 4. Evidence already collected (don't re-measure, build on it)

1. **It does use its inputs**: zeroing depth degrades val 9.5–35× (measured
   perturbation table, §7 probe). Not an unplugged-input bug.
2. **Depth metric sensitivity is knife-edge**: +10 cm offset or ×1.10 scale is
   WORSE than no depth at all. Holes are benign (4×).
3. **Attention is diffuse**: the encoder's internal pooling attention, projected
   onto images, sits on grippers/table edges/background — not objects (entropy
   0.66–0.78 vs 0.58 for a ResNet policy whose attention locks onto the
   penguin/basket). The selection mechanism is not finding the task.
4. **The stem sees ONE token** — stem cross-attention over the encoder output is
   trivially uniform (verified: softmax over N=1). All spatial selection happens
   inside the encoder. (DP3 also pools to one token, so this alone doesn't
   explain the gap — but it concentrates all failure into the pooling stage.)
5. **Colour ceiling ruled out**: colour was restored end-to-end with validated
   alignment and channel order (automated blue-basket gates); it didn't help
   through this encoder.
6. Augmentation asymmetry (see suspect #1).

## 5. Ranked suspect list — each with a concrete test

**S1 — The RGBD path skips ALL image augmentation. (top suspect, cheapest test)**
In `hpt.py` there is a live `TODO(aug)`: when depth is concatenated (4-channel),
the standard train-time augs (random crop/rotate, colour jitter) are SKIPPED —
applying the 3-channel Compose would break RGB↔depth pixel correspondence, so it
was deferred and never fixed. Meanwhile every RGB policy trains with crops/jitter,
and DP3 has cloud-space jitter augs. Adapt3R trains on raw, un-augmented frames —
consistent with its early-peak-then-overfit curves.
*Test:* implement geometric augs applied to all 4 channels jointly (crop/rotate
with NEAREST for the depth channel + intrinsics-consistent crop, photometric on
RGB only), retrain `wb_adapt3r_human` a few hundred epochs, compare at matched
epochs vs 0.0895.

**S2 — NeRF pos-enc fed unnormalized metres. (subtle, high plausibility)**
Original Adapt3R operates in normalized workspace bounds (LIBERO-style, roughly
[-1,1]). Our port feeds raw metric xyz — 0.2…8 m — into sinusoidal bands up to
2⁹: at 5 m, sin(512·5) is fully aliased; most embedding dims are noise for far
points, and near-table resolution is wasted. The eef-frame variant helping
(+0.0055) is consistent — it re-centres coordinates near 0.
*Test:* normalize xyz by scene bounds (or the 1.5 m eef ball) before pos-enc;
or drop bands above ~2⁴. Encoder-only change.

**S3 — No spatial crop: 256 patch-points include ceiling/background.**
Adapt3R's per-task scene-bounds crop is an unimplemented TODO in the port. DP3
crops 0.25–2.0 m; Adapt3R attends over everything, and §4.3 shows attention on
background. With only 256 points, budget spent on the ceiling is budget not spent
on the penguin.
*Test:* mask depth outside 0.25–2.0 m before lift (invalid→dummy), or implement
`crop_bounds`. Combines naturally with S2.

**S4 — Vision-path trainable capacity (0.1 M vs the ~10 M capacity law).**
*Test:* `backbone="resnet18", finetune_backbone=True` (supported flags) — a
fine-tuned CNN backbone inside the same lift/pool pipeline. If capacity is the
story, this closes most of the gap in one run.

**S5 — Feature/pos-enc mixing width (60-d each, concat 120).**
hidden_dim=60 (NeRF divisibility constraint) squeezes 384-d DINO features through
a 60-d projection. *Test:* hidden_dim 120 or 240 (still %6==0).

**S6 — Pooling stage itself** (single AttentionExtractor, few heads): try more
queries/heads, or output 4 tokens instead of 1 (stem handles N tokens natively).

Ordering rationale: S1+S2+S3 are cheap, orthogonal, and each has direct
supporting evidence; S4 is the single most decisive-but-expensive test; S5/S6
are refinements once the big levers are known.

## 6. How to run (identical protocol or the comparison is void)

```bash
# camera-frame human Adapt3R (the 0.0895 baseline to beat first)
python egomimic/trainHydra.py --config-name=experiments/wholebody_image/wb_adapt3r_human \
  name=RBY1_adapt3r_human description=adapt3r_human_yourfix \
  data.train_datasets.dataset1.datasets.rl2_lab.folder_path=<DS> \
  data.valid_datasets.dataset1.datasets.eth_lab.folder_path=<DS>
# DS = datasets/human_fullpp_rgbd  (eef variant: wb_adapt3r_human_eef + human_fullpp_rgbd_eef)
```
- Val = 20% episode holdout, seed 42 → the SAME 27 episodes as every number in §1.
  Do not change `valid_ratio`. Gate metric:
  `Valid/rby1_actions_joint_base_torso_head_arm_hand_mae_avg` (+ `_manip_` variant).
- 2000 epochs, keep T_max/optimizer as-is. Best-val AND final both reported.
- Sanity gates before believing any run: aug_debug PNGs (basket must be BLUE),
  and a depth-zero probe (val must degrade ≥5× or depth isn't wired).

## 7. Cluster artifacts (read access via coc-skynet-access)

Root `/coc/flash7/czhang883/Documents/EgoVerse/`:
- datasets: `datasets/human_fullpp_rgbd` (14 G), `datasets/human_fullpp_rgbd_eef`,
  `datasets/rby1_teleop_colour_rgbd`, `datasets/rby1_teleop_slamrect_rgbd`
- checkpoints: `logs/RBY1_adapt3r_human/adapt3r_human_2k/`,
  `logs/RBY1_adapt3r_human_eef/adapt3r_human_eef_2k/`,
  `logs/RBY1_adapt3r_slamrect/adapt3r_slamrect_2k/`,
  `logs/RBY1_adapt3r_tel_colour/adapt3r_tel_colour_rgb_2k/` (all final ep1999)
- probes/scripts (in `/coc/flash7/czhang883/tmp/`): `a3r_depth_probe.sbatch`
  (perturbation table), `attn_new4.sbatch` (attention visualization incl. the
  encoder-internal pooling hook), `param_census.sbatch` (per-module param count)
- data background: `ai_docs/rgbd_data_handoff.md` (this repo) — frames,
  intrinsics, alignment residuals, action layout, the 60 Hz row-rate caveat, the
  `actions.joint` vs `actions.joint_base_torso_head_arm_hand` trap.

## 8. Unit-level checks that must stay green after any change

```python
# per-batch extrinsics plumbing (the eef variant's core mechanism)
enc = Adapt3R3DEncoder(..., extrinsics=identity, ...)
a = enc(x)                      # static-E path
enc.set_batch_extrinsics(E)     # [B,16] flattened 4x4
b = enc(x)                      # must differ from a
enc._batch_E = None
assert torch.allclose(enc(x), a)   # static path bit-identical after clear
```
Serving must RAISE when `eef_T` is required but absent (already implemented —
don't soften it; a silent camera-frame fallback with eef weights is undebuggable).

*Handed off 2026-08-22. Questions → Ye. The one-sentence version of the mission:
find which of S1–S6 (or something we missed) explains why semantics+geometry
loses to geometry alone in this codebase.*

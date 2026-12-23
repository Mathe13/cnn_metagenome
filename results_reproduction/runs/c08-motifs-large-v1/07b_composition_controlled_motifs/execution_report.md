# Composition-Controlled Motif Perturbation Report (`c08-motifs-large-v1`)

- **Protocol:** `c08_composition_controlled_motifs_v1`
- **Profile:** `large` | **Smoke Test:** `False`
- **Fragments evaluated:** `200000` (`13683` species)
- **Models completed:** `resnet_clean_species, resnet_noise_species, convnext_zero_species, convnext_transfer_species, convnext_noise_species`
- **Controls:** `uniform_random, gc_exact, gc_relaxed, complexity_exact, complexity_relaxed, joint_gc_complexity_exact, joint_gc_complexity_relaxed, mononucleotide_exact`
- **Total runtime:** `27920.172s` | **Scan:** `2679.441s` | **Peak VRAM:** `4049.39 MB`

## Status summary by control strategy

```json
{
  "complexity_exact::not_supported_under_control": 155,
  "complexity_exact::supported_under_complexity_control": 149,
  "complexity_relaxed::not_supported_under_control": 144,
  "complexity_relaxed::supported_under_complexity_control": 160,
  "gc_exact::not_supported_under_control": 103,
  "gc_exact::significance_not_retained_under_gc_control": 66,
  "gc_exact::supported_under_gc_control": 135,
  "gc_relaxed::not_supported_under_control": 108,
  "gc_relaxed::significance_not_retained_under_gc_control": 51,
  "gc_relaxed::supported_under_gc_control": 145,
  "joint_gc_complexity_exact::not_supported_under_control": 211,
  "joint_gc_complexity_exact::supported_under_joint_control": 93,
  "joint_gc_complexity_relaxed::not_supported_under_control": 141,
  "joint_gc_complexity_relaxed::supported_under_joint_control": 163,
  "mononucleotide_exact::not_supported_under_control": 157,
  "mononucleotide_exact::supported_under_control": 136,
  "uniform_random::not_supported_under_control": 139,
  "uniform_random::supported_under_uniform_control": 165
}
```
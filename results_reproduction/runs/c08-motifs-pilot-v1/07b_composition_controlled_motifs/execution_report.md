# Composition-Controlled Motif Perturbation Report (`c08-motifs-pilot-v1`)

- **Protocol:** `c08_composition_controlled_motifs_v1`
- **Profile:** `pilot` | **Smoke Test:** `False`
- **Fragments evaluated:** `2048` (`2048` species)
- **Models completed:** `resnet_clean_species, resnet_noise_species, convnext_zero_species, convnext_transfer_species, convnext_noise_species`
- **Controls:** `uniform_random, gc_exact, gc_relaxed, complexity_exact, complexity_relaxed, joint_gc_complexity_exact, joint_gc_complexity_relaxed, mononucleotide_exact`
- **Total runtime:** `594.329s` | **Scan:** `266.188s` | **Peak VRAM:** `2892.96 MB`

## Status summary by control strategy

```json
{
  "complexity_exact::insufficient_support": 11,
  "complexity_exact::not_supported_under_control": 277,
  "complexity_exact::supported_under_complexity_control": 16,
  "complexity_relaxed::not_supported_under_control": 290,
  "complexity_relaxed::supported_under_complexity_control": 14,
  "gc_exact::not_supported_under_control": 266,
  "gc_exact::significance_not_retained_under_gc_control": 37,
  "gc_exact::supported_under_gc_control": 1,
  "gc_relaxed::not_supported_under_control": 265,
  "gc_relaxed::significance_not_retained_under_gc_control": 37,
  "gc_relaxed::supported_under_gc_control": 2,
  "joint_gc_complexity_exact::insufficient_support": 23,
  "joint_gc_complexity_exact::not_supported_under_control": 279,
  "joint_gc_complexity_exact::supported_under_joint_control": 2,
  "joint_gc_complexity_relaxed::not_supported_under_control": 304,
  "mononucleotide_exact::not_supported_under_control": 293,
  "uniform_random::not_supported_under_control": 266,
  "uniform_random::supported_under_uniform_control": 38
}
```
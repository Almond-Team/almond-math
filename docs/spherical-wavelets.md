# Surface and spherical details

MeshLevel takes an oriented parent and a fine topology, a bijection from parent
edges to new vertex indices and fine vertex integration weights. Original
indices form a prefix. To keep an attribute seam, use its split chart topology.
Each edge stores the midpoint residual once. Each endpoint receives half the
fine midpoint mass and the corresponding share of the residual divided by
the updated coarse mass. Pass these masses to the next coarser level. Undo the
updates before predicting the fine field.

Sphere indexes eight root octants followed by three differences per parent
in breadth-first order. The reference child is central. Differences together
with the solid-angle mean determine all four samples. Pass the same base
field to analysis and synthesis for residual coding. Panorama takes longitude
and latitude in radians and an explicit seam and row orientation. Use separate
layer IDs at depth jumps. Coverage zero excludes the texel. Preserve the child
masks and residuals when reducing mixed visibility. The axial conversion
requires a positive ray cosine.

Run `./tools/spectral/series.ps1 -Suite sphere` with release-benchmarks.
[Example](../examples/spherical_field.hpp) and [measurements](sphere.csv)
use a 129×64 north-first panorama and 2048 octahedral cells. Every method
stores 256 doubles, with a fixed prefix to avoid index overhead. The hybrid
uses 64 SH coefficients and 192 residual coefficients. SH uses degree 15.
Basis caches are separate and range from zero to 4 MiB. All samples are valid.
Errors are solid-angle weighted RMS. Reprojection alone gives 0.00754 on
light and 0.08089 on range. Reconstruction times below are first-series
medians over 15 repetitions, including zero fill.

| Method | Light RMS | Range RMS | Light µs | Range µs |
|---|---:|---:|---:|---:|
| SH | 0.06948 | 0.15067 | 179.1 | 188.5 |
| Wavelet prefix | 0.19951 | 0.17522 | 11.4 | 11.4 |
| Hybrid | 0.24281 | 0.16828 | 43.2 | 44.0 |

On these fields SH gives the smallest error. Fixed prefix residuals can
miss localized peaks, particularly when the base already used a quarter
of the budget. The CSV separates truncation on the resampled grid from the
overall error against the analytic field.

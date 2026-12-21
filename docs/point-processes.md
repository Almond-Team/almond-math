# Spatial sampling

Use fixed_count for a fixed budget and poisson for intensity per unit area.
The rectangle is half open from the origin. Counts and coordinates occupy
separate Philox steps. For λ=8 on the unit square the validation checks
65536 realizations with seed 123456789 and distinct replicate IDs. For the
two halves compare centered first moments, second moments and cross moment
against 0, 4 and 0, with six standard errors using variances 4, 36 and 16.

Disk accepts candidates in order and reports exhaustion and the number
attempted. It promises a minimum distance. It can stop before saturation.
Wrap the metric for a torus, use open edges otherwise. For surface samples
use exclude with the appropriate metric. On two perpendicular sheets the
test uses a chord of √2 and an unfolded distance of 2. A cutoff of 1.6
distinguishes them. The generic metric path exhaustively checks prior points.
Surface mass transitions accept symmetric nonnegative P1 mass matrices.
Rows are divided by their masses. The dense transition representation
requires quadratic storage and targets small active sets.

Pairs counts unordered neighbors through radius r, with the translation
correction 1 / ((1−|dx|/width)(1−|dy|/height)) on open rectangles. Ripley's
K scales by twice the area divided by n(n−1). Limit r to half the short side.
The spectrum bins point counts into square cells, removes their weighted
mean before applying a separable box or Hann window and divides squared
FFT magnitudes by n times the mean squared window. DC is excluded.
Frequency ring k spans [k/L,(k+1)/L) cycles per unit length.

Run `./tools/spectral/series.ps1 -Suite points` in the release benchmark
profile. [Results](points.csv) compare the supplied void-and-cluster rank
table, a lattice, Poisson input and disk selection in a 16×16 grid with
unit side. First ring powers were 0.0074, 0, 1.649 and 0.188 respectively.
The Poisson count was 55 for an expected 64. Each other set had 64 points.
A single realization cannot establish a blue-noise process.

For 64, 256 and 1024 selected points at density 64, the disk index plus
output took 2, 8 and 32 KiB. It rejected 65%, 62% and 67% of candidates.
First-series medians for the largest case were 238 µs to select, 2041 µs
for exhaustive pair checks and 261 µs for the spectrum. Candidate generation
is external. The report lists FFT working buffers separately from the index.

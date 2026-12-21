# Finite Gaussian fields and dense regression

Use gp::Kernel on real coordinate spans. Variance scales every kernel.
Length is a Euclidean scale. Shape is the period for periodic kernels
and α for rational quadratic. White covariance uses exact coordinate
equality. Observation noise belongs on the measurement diagonal.
Combinations propagate common parameter directions by the sum and
product rules. For an independent parameter, provide the corresponding
covariance differential to Model::derivative.

Features stores B√S with nonnegative variances. Specify one weight per
SH degree or per complete surface cluster to preserve basis independence.
Use the same revision for coefficients and basis. The explicit dense
covariance check rejects the geodesic example with eigenvalue −0.1904,
even with large measurement noise. DrawFactor uses residual diagonal
pivots, records rank and tolerance 64 ε n max|K|, and samples the retained
columns with distinct pairs of Philox dimensions.

Model::prepare accepts a row-major training covariance, noise variances,
an explicit numerical diagonal shift and input, kernel and noise revisions.
Preparation validates PSD and factors the regularized matrix with strict
DenseCholesky, taking O(n³) work and O(n²) memory. Advance revisions when
corresponding inputs change. Use update for new observations and prior
means. Changes to the covariance require prepare again. The log likelihood
uses the actual regularized matrix. Its fixed-mean derivative solves a
block of differential columns and forms the trace without an explicit
inverse.

Prediction takes a training-by-test cross block, test-by-test prior block,
prior means and future measurement variances. The full posterior covariance
is for the latent field. Only measurement variance is added for observation
uncertainty. A negative diagonal within 64 ε n times the prior diagonal is
clamped to zero. Larger violations fail. Use Forecast::factor for a joint
conditional draw. Slang fields.slang accepts the weighted basis, latent
coefficients and prepared cross products with α and L⁻¹K. It computes
marginals, leaving the full joint covariance on CPU.

## Held-out checks

Run `./tools/spectral/series.ps1 -Suite fields` with release-benchmarks.
[The example](../examples/field_regression.hpp) holds out 16 directions
on an octahedral grid. It models light and the range residual after
subtracting 4+z. Both use a noise variance of 0.01 and no shift. Compare
[all runs](fields.csv) with coverage of mean ±1.96 latent standard
deviations. These deterministic test sets are too small to infer calibration.

| Field | Training points | SH modes | RMSE | Coverage |
|---|---:|---:|---:|---:|
| Light | 8 | 4 | 0.153 | 15/16 |
| Light | 8 | 16 | 0.193 | 15/16 |
| Light | 32 | 4 | 0.181 | 10/16 |
| Light | 32 | 16 | 0.114 | 14/16 |
| Range | 8 | 4 | 0.115 | 13/16 |
| Range | 8 | 16 | 0.088 | 16/16 |
| Range | 32 | 4 | 0.112 | 6/16 |
| Range | 32 | 16 | 0.031 | 16/16 |

At 32 observations and 16 modes the first light series took 21.39 µs
to prepare from covariance blocks, 1.01 µs to replace observations and
14.15 µs to predict all 16 points. The factor and two vectors took
8704 bytes. Covariance construction and temporary solves are separate.
The four-mode range model produces overly narrow intervals on this field.

## Prepared channels

Use `batch::synthesize` from `almond/math/batch/fields.hpp` to apply the same
prepared features to multiple coefficient vectors. A column is one field.
The input has one row per mode and the output has one row per site. Strides
are positive counts of doubles, with contiguous planes, interleaved or
padded storage. Zero columns are valid. Pass the feature revision with the
input. Advance the revision when the basis changes. The implementation uses
the same alias checks and channel accumulation loop as PSH, and rejects
overlap before writing. There is no temporary allocation. Discard output on
arithmetic overflow.

For the conditional mean alone, `Model::predict_mean_into` takes the
training-by-query cross covariance, prior means, revision and a separate
output span. The output contains one double per query. No dense query-by-query
matrix is required. `predict` also returns uncertainty and checks the full
posterior covariance.

# Finite wavelet grids

`wavelet::Plan::make({x,y,z},depth,filter,boundary,axes)` describes dense
x-fastest samples. Bits 1, 2 and 4 select x, y and z. A level transforms
only the preceding low box. Every selected axis must have at least two
samples at the start of each level. The low and detail lengths are ceil(n/2)
and floor(n/2). The caller supplies data and disjoint scratch of at least
`scratch(traversal)` samples. Failure during lifting can leave earlier
lines transformed. Preserve the input separately if rollback is needed.

Haar uses orthonormal sum and difference, retaining the odd tail. For the
CDF filters split even and odd first. Periodic extension wraps each band
independently. Symmetric extension repeats that band's end sample for the
single missing neighbor. Integer 5/3 subtracts floor((a+b)/2) then adds
floor((d0+d1+2)/4). Signed 64-bit intermediates and checked 32-bit stores
prevent wrapping. Real 5/3 omits rounding. Real 9/7 uses four lifting
steps, low gain 1.1496043988602418 and reciprocal high gain. Inversion
undoes gains, lifting, axes and levels in reverse order. See the [lifting
coefficients](https://github.com/uclouvain/openjpeg/blob/master/src/lib/openjp2/dwt.c)
and [independent bior4.4 taps](https://github.com/PyWavelets/pywt/blob/main/pywt/_extensions/c/wavelets_coeffs.template.h).
Periodic even tests use centred convolution with positive odd-centre detail.

Thresholding leaves the deepest low box intact and clears magnitudes at or
below the cutoff. Soft mode subtracts the cutoff from larger magnitudes.
Report the count of surviving details and compare reconstructed samples
in their original domain, since the biorthogonal coefficients need not
preserve squared norms. The small-grid test limits are 8e-6 FP32 and
1e-13 FP64 RMS.

After building almond-math-google-benchmarks in release-benchmarks run
`./tools/spectral/series.ps1 -Suite wavelets`. [Results](wavelets.csv)
cover two series of 15 repetitions, three FP32 channels stored in separate
planes, three levels, input restore plus forward and inverse. Cases are
65537, 257×255 and 65×33×31. Tiles gather up to eight independent lines
and process corresponding samples together. They require eight times the
scratch capacity and tail handling. On the 9/7 texture the two series
achieved 41 and 18 Msamples/s by lines, 81 and 51 by tiles. A single
signal had no consistent gain, so traversal is explicit. Texture RMS
before threshold was 1.59e-7, rising to 0.01382 after soft cutoff 0.025.

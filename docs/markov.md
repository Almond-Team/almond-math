# Finite and sampled chains

Transition takes row-major probabilities and a finite tolerance in [0,1).
Use from_weights for unnormalized input. Closed communicating classes each
supply one stationary law. Check the period separately before assuming
convergence. A transient singleton without a return path has period zero.
The [flame example](../examples/flame.hpp) selects by density initially,
then density times chaos in the previous row. Only a copy goes through the
final map. The CPU check uses the two maps from variation.slang.

For Metropolis–Hastings supply an open uniform variate, the current and
proposed log target and both log proposal densities. A valid rejection
advances the attempt counter. Include the unchanged state in the trace.
Outside support and a zero reverse probability have distinct decisions.
Invalid inputs leave the chain unchanged. A logical binary stream uses the
chain ID, step and retry with Philox. The 129-chain shader check covers 2048
steps, 128 warmup steps and reversed lanes. It compares a rolling checksum,
transition count, attempts, final state and frequency on source and IR.

Use autocovariance for the centered linear sequence, fixed n or overlap
n−k divisors. ProductPlan pads to a power of two covering 2n−1. For
diagnose provide equal length chains in chain-major order. Warmup is per
chain, then split the remainder in half, discarding the middle sample for
odd lengths. At least two chains with eight retained points each are needed.
Rank mode uses pooled average ranks and normal scores (rank−3/8)/(N+1/4).
It reports uncertainty in score units. Use original scores for the mean
of the observable. Split R-hat compares pooled and within-half variance.
Zero within variance is diagnosed. The default window sums positive,
nonincreasing adjacent autocorrelation pairs. Fixed windows include the
specified last lag. ESS=N/τ, MCSE=√(variance/ESS). An apparently high
ESS does not resolve a disagreement among chains.

Run `./tools/spectral/series.ps1 -Suite markov` after building the release
Google target. [Results](markov.csv) show 4096-lag direct computation took
13.34 and 6.75 ms versus 1.59 and 0.93 ms for FFT including setup.
The simulated two-state law has correlation 0.7^k and asymptotic ESS/N
3/17. Trajectory rows report this analytic throughput model for 128 steps,
including preparation of active indices. At one in eight active, SoA gave
5.72 and 6.10 million effective draws/s and compaction gave 4.54 and 7.74.
The ordering changed, so neither method is selected globally. The separate
correlation rows use empirical ESS and time only the diagnostic.

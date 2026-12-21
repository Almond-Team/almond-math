# Surface modes

Pass a common stiffness and mass to surface_spectrum::prepare. Record the
topology revision, geometry revision and mass convention in Metric. Advance
the revision and recompute after edits. Use consistent mass for the full P1
inner product or lumped mass for diagonal application. Keep the same mass for
analysis, reconstruction error and normalization. A filter rejects stale
revision tags. Changing boundary conditions also requires a new spectrum.

Cut::expand requests additional modes when the last cluster is truncated.
Shrink can leave zero modes. Reject reports a conflict. The existing project
can still use arbitrary mode indices. The cluster tolerance and the confirmed
right edge travel with the spectrum. Use one weight per cluster, evaluated at
the nonnegative cluster mean. The heat kernel uses exp(−tλ) for positive t.
HKS is a diagonal sum of squared modes with these weights. The test on two
components includes independent constant modes, rotations and permutations.

Run `./tools/spectral/series.ps1 -Suite modes`. The [data](modes.csv)
use the octahedron projected to the unit sphere after each midpoint split.
The first 16 modes are grouped into analytic shells with multiplicities
1, 3, 5 and 7. Mesh discretization can split the continuum multiplicities.
The reported projection errors are maximum relative mass-norm errors for
the sampled real spherical harmonics projected onto the corresponding shell.
On 66 then 258 vertices the worst degree-three eigenvalue deviation from
12 decreased from 2.334 to 0.647, and the projection error from 0.154 to
0.0307. Maximum residuals were 9.18e−9 and 3.18e−8. Mass orthogonality
errors were below 1.2e−15.

For 258 vertices the first series took 130.77 ms to prepare, 5.73 µs to
project, 2.97 µs to reconstruct and 8.74 µs per heat application (69.21 µs
for eight channels). Stored scalar and index arrays occupied 39544 bytes,
excluding allocator overhead and solver scratch. Truncating |x| to 16 modes
left 0.278 mass-norm error. Choose more complete shells if this error matters.

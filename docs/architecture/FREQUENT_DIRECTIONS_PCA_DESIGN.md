# Frequent-Directions PCA: Design and Numerical Contract

**Status:** Proposed design; not an implemented API  
**Scope:** Optional bounded-memory PCA strategy in `aljabr-classical-ml`  
**Baseline:** Java / IEEE 754 binary64

## 1. Motivation and non-goals

The existing `StreamingPrincipalComponentAnalysis` stores an exact online feature-by-feature co-moment matrix. Its memory is (O(d^2)) for (d) features and its final decomposition is covariance eigendecomposition. It is a useful exact-covariance streaming path, but covariance formation squares the spectral condition number.

A sketch-based strategy is worth considering when feature dimension is large and the caller wants a controlled low-rank approximation with memory proportional to a configured sketch size rather than (d^2).

This strategy must be separate from the existing class. It is not an exact replacement, and it does **not** promise to retain every weak singular direction. Frequent Directions is designed to preserve leading covariance structure with a deterministic approximation guarantee; small directions may be deliberately shrunk or discarded.

Non-goals for an initial implementation:

- replacing or changing the guarantees of exact-covariance streaming PCA;
- retaining raw observations;
- claiming bitwise-identical results across different merge trees;
- supporting every preprocessing option before its numerical semantics are designed;
- adding a new Gradle module or duplicating SVD.

## 2. Candidate algorithm

Use a Frequent-Directions row sketch (B) with configured sketch size (ell), where the requested component count (k) satisfies (0 < k < ell). The sketch stores at most (ell) rows and (d) columns.

When compression is required:

1. Compute the canonical Aljabr SVD of the current sketch.
2. Let (delta) be the square of the smallest singular value used by the selected Frequent-Directions variant.
3. Shrink each squared singular value by (delta), clamping at zero.
4. Rebuild the sketch from the right singular vectors and the square roots of the shrunken values.
5. Clear unused sketch rows.

The exact row-count convention, compression trigger and treatment of zero singular values must be fixed in code and tests before the API is committed. The implementation must use the existing `SingularValueDecomposition`; it must not add a second SVD implementation.

The persistent sketch storage is (O(ell d)). Compression uses bounded temporary storage of the same order plus the SVD workspace. This is smaller than (O(d^2)) when (ell) is much smaller than (d).

## 3. Correct centering without retaining observations

A naïve sketch of raw observations represents uncentered second moments, not PCA's centered scatter. Centering must be part of the streaming update itself.

Maintain a running count (n) and mean (mu_n). For a new observation (x), define

[
r = x - mu_n,qquad
w = sqrt{rac{n}{n+1}},r
]

for (n > 0). Append (w) to the sketch, then update the mean to (mu_{n+1}).

This is the multivariate Welford identity: the exact centered scatter update is

[
S_{n+1} = S_n + rac{n}{n+1}rr^T = S_n + w^T w
]

where (w) is treated as a row vector. Thus, before sketch compression, the row stream whose covariance is being approximated is exactly the centered scatter stream. The original observations are not needed.

Implementation must use overflow-aware difference and scaling operations. It must reject non-finite input with coordinates, and must not silently accept an unrepresentable mean update or residual.

## 4. Merge semantics

For two worker-local summaries (A) and (B), with counts (n_A,n_B), means (mu_A,mu_B), and centered scatter matrices (S_A,S_B), the exact combined scatter is

[
S = S_A + S_B +
rac{n_A n_B}{n_A+n_B}
(mu_A-mu_B)(mu_A-mu_B)^T.
]

Therefore, a merge can be represented without raw observations:

1. append the rows of sketch (B_A);
2. append the rows of sketch (B_B);
3. append the between-partition correction row
   [
   c = sqrt{rac{n_A n_B}{n_A+n_B}}(mu_A-mu_B);
   ]
4. compress the combined sketch;
5. update the merged count and mean.

The correction row is essential. Concatenating worker sketches without it would omit between-partition variance.

A merged sketch is an approximation, not an exact sufficient statistic. The merge operation must not mutate its source. Merge order may change the numerical result.

## 5. Approximation contract

The selected Frequent-Directions variant must document its exact theorem and parameter convention. For the standard sketch-size-(ell) formulation, the target directional covariance guarantee is of the form

[
0 leq |Ax|_2^2-|Bx|_2^2
leq rac{|A|_F^2}{ell-k}
quad 	ext{for unit }x,; k<ell,
]

with (A) the centered row stream and (B) its sketch. The implementation must verify that its compression convention and indexing match the theorem before publishing this bound as an API guarantee.

For merged worker sketches, local sketch approximation error and the final merge compression error must be accounted for additively. Do not claim the single-stream bound unchanged for arbitrary merge trees unless a proof for the exact merge procedure establishes it. A first implementation may expose configuration and diagnostics while describing merge error conservatively, but it must not advertise an unsupported global bound.

This guarantee controls covariance quadratic-form loss. It is not a per-singular-vector accuracy guarantee and does not guarantee recovery of every weak component. Component comparisons should use subspace metrics when eigenvalues are clustered.

## 6. Preprocessing scope

The first implementation should support centered-only PCA. Standardization and whitening should be added only after their effect on sketch scaling, approximation bounds, and merge correction has been specified.

In particular, changing feature scales during ingestion changes the geometry of every previously sketched row. A per-feature dynamic rescaling shortcut must not be introduced without transforming the sketch consistently and revisiting the error accounting.

## 7. Public API and ownership

Candidate API name: `FrequentDirectionsPCA` (or `SketchingPrincipalComponentAnalysis` after package naming review). Keep it in the existing `aljabr-classical-ml` module and decomposition package.

The public contract should make these values explicit:

- feature count;
- sketch size (ell);
- requested retained component count (k);
- observation count;
- immutable fitted PCA model;
- approximation diagnostics, including configured sketch size and compression count.

Instances should be mutable, single-writer and not thread-safe, matching the existing online accumulator conventions. `add`, `addAll`, and `merge` should return the trainer for fluent use. Inputs and snapshots must be defensively handled.

Do not expose mutable sketch storage. Do not add a generic sketch SPI until a second genuinely different sketch algorithm needs the same stable contract.

## 8. Validation required before implementation is considered complete

- Verify the Welford residual-row identity against exact centered scatter on deterministic small datasets.
- Verify merge correction against exact batch concatenation for multiple partition trees.
- Verify sketch storage remains bounded independently of observation count.
- Verify compression preserves symmetry/positive-semidefinite covariance semantics within rounding tolerance.
- Compare top-(k) covariance quadratic forms against exact batch PCA and check the documented bound.
- Include rank-deficient, repeated-spectrum, highly scaled, constant-feature and non-finite inputs.
- Test (k < ell), invalid dimensions, minimum supported sketch sizes and repeated compression.
- Test merge with empty, singleton and differently sized partitions; verify the source trainer is unchanged.
- Measure approximation error as (ell) varies; do not use a single happy-path fixture as evidence of the theorem.
- Compare principal subspaces rather than raw component signs for clustered spectra.

## 9. Implementation decision

Proceed with a focused prototype only after the compression convention and merged-error accounting have been independently checked against the chosen Frequent-Directions reference. Keep exact-covariance streaming PCA as the default exact-statistics path. Expose the sketch strategy as an explicitly approximate alternative with its own name, configuration and diagnostics.

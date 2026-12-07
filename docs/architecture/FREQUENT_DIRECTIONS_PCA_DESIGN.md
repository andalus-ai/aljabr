# Frequent-Directions PCA: Design and Numerical Contract

**Status:** Proposed design; not an implemented API  
**Scope:** Optional bounded-memory PCA strategy in `aljabr-classical-ml`  
**Precision baseline:** IEEE 754 binary64

## 1. Motivation and non-goals

The existing `StreamingPrincipalComponentAnalysis` stores an exact online feature-by-feature co-moment matrix. Its state is O(d²) for d features, and its final decomposition is a covariance eigendecomposition. A sketch-based strategy is worth considering when d is large and the caller accepts a controlled low-rank approximation in exchange for O(ell·d) sketch storage.

Keep this strategy separate from exact-covariance streaming PCA. It is not an exact replacement and does not promise to recover every weak singular direction. It approximates leading covariance structure with a deterministic guarantee.

Initial non-goals:

- changing the guarantees of exact-covariance streaming PCA;
- retaining raw observations;
- claiming bitwise-identical results across different merge trees;
- standardization and whitening before their sketch semantics are specified;
- adding a new Gradle module or duplicating SVD.

## 2. Exact Frequent-Directions variant

Use the efficient buffered Frequent-Directions variant described by Ghashami et al. with sketch parameter ell:

- Require 0 < k < ell and ell ≤ d, where k is the requested retained component count and d is the feature count.
- Maintain a 2ell-by-d row buffer. Append incoming rows to zero rows.
- When the buffer has no zero rows, compute its canonical SVD, with descending singular values.
- Let delta = sigma_ell², using one-based singular-value indexing.
- Replace the buffer with ell rows:
  B_i = sqrt(max(sigma_i² - delta, 0)) · v_iᵀ, for i = 1..ell.
- Zero the remaining ell rows.

The same compression is performed when finalizing a partial buffer. Because ell ≤ d, Aljabr's thin SVD of a 2ell-by-d buffer exposes at least the ell-th singular value required by the shrink step. The sketch returned by finalization has exactly ell rows, with zero padding as needed.

This buffered variant uses O(ell·d) persistent storage and performs O(n·d·ell) total arithmetic under the standard SVD cost model, amortizing a compression over ell appended rows. A compression still has a larger individual latency than an ordinary row append; do not claim a worst-case O(d·ell) update bound. The paper describes a separate maintenance technique for that stronger worst-case bound, which is not part of this first implementation.

Use `SingularValueDecomposition` from Aljabr Linear Algebra. Do not add another SVD implementation. Validate finite input rows and all intermediate values; fail explicitly on unrepresentable norms or shrink values.

## 3. Correct centering without retaining observations

A sketch of raw observations represents uncentered second moments. PCA instead needs centered scatter. Center during ingestion using the multivariate Welford identity.

Maintain count n and mean mu_n. For a new observation x, when n > 0:

- r = x - mu_n
- w = sqrt(n / (n + 1)) · r
- append w as a row to the FD sketch
- update mu_(n+1) = mu_n + r / (n + 1)

The exact centered-scatter update is:

S_(n+1) = S_n + (n / (n + 1)) · r rᵀ = S_n + wᵀw

Here w is a row vector, so wᵀw is its feature-by-feature outer product. The first observation initializes the mean and contributes no sketch row. After n observations, the appended rows have the same Gram matrix as the full centered observation matrix. No raw observation needs to be retained.

Use overflow-aware difference and scaling operations. Reject non-finite input with coordinates, and fail if a residual or mean update is not representable. The exact-arithmetic theorem does not eliminate floating-point rounding; numerical tests must quantify it.

## 4. Correct merge semantics for centered streams

For worker summaries A and B, with counts n_A and n_B, means mu_A and mu_B, and centered scatter matrices S_A and S_B, the exact merged scatter is:

S = S_A + S_B
    + (n_A n_B / (n_A + n_B)) · (mu_A - mu_B)(mu_A - mu_B)ᵀ

Therefore, create the between-partition correction row:

c = sqrt(n_A n_B / (n_A + n_B)) · (mu_A - mu_B)

A correct merge must:

1. append the ell rows of worker sketch A;
2. append the ell rows of worker sketch B;
3. append c when both workers are non-empty;
4. run the same FD buffered update/compression process over those rows;
5. finalize to an ell-row sketch;
6. update count and mean using the parallel-mean identity.

The correction row is essential. Concatenating worker sketches alone omits between-partition variance. Empty-worker cases should be handled without manufacturing a correction row. The source workers must remain unchanged.

### Merge error guarantee

The FD paper proves mergeability, not merely an informal additive-error heuristic. If worker sketches have shrinkage budgets Delta_A and Delta_B, the merged sketch formed by running FD on their stacked summaries incurs:

Delta_merged = Delta_A + Delta_B + delta_merge

where delta_merge is the shrinkage from the merge compression. The proof shows that the merged summary preserves the same FD invariants and therefore inherits the standard covariance and projection bounds for the combined input matrix.

For centered PCA, the correction row makes the Gram matrix of the merged representation equal to the globally centered scatter before sketch approximation. The FD merge theorem can therefore be applied to the corrected row representation. Repeated tree merges preserve the theorem by induction, while floating-point results may still vary with merge order.

## 5. Approximation contract

For a row matrix A and its ell-row FD sketch B, the standard covariance guarantee is:

0 ⪯ AᵀA - BᵀB

and, for every integer k with 0 ≤ k < ell:

||AᵀA - BᵀB||₂ ≤ ||A - A_k||_F² / (ell - k)

Here A_k is the best rank-k approximation to A. This is an additive spectral covariance bound. It is not a per-singular-vector accuracy guarantee and does not guarantee recovery of every weak component.

The corresponding projection guarantee is:

||A - π_(B_k)(A)||_F²
    ≤ (1 + k / (ell - k)) · ||A - A_k||_F²

where π_(B_k) projects onto the top-k right-singular subspace of B. With ell = ceil(k + k/epsilon), this gives the familiar (1 + epsilon) relative projection-error form.

For PCA, A is the centered observation matrix (or any row representation with the same Gram matrix), and covariance scaling by 1/(n - 1) scales the spectral error bound by the same factor. Report the guarantee as an exact-arithmetic algorithmic bound; separately document floating-point effects.

The implementation may track total shrinkage mass as a diagnostic, but must not present that value as a verified floating-point error certificate without accounting for rounding in SVD, mean updates and row construction.

## 6. Preprocessing scope

The first implementation supports centered-only PCA. Standardization and whitening are deferred. Changing feature scales during ingestion changes every previous sketch row; dynamic per-feature rescaling must not be introduced unless the sketch is transformed consistently and the approximation analysis is revisited.

## 7. Public API and ownership

Candidate name: `FrequentDirectionsPCA`, in the existing `aljabr-classical-ml` decomposition package.

The public contract should make these values explicit:

- feature count d;
- sketch size ell;
- retained component count k;
- observation count;
- immutable fitted PCA model;
- diagnostics such as compression count and configured sketch size.

Instances are mutable, single-writer and not thread-safe, consistent with existing online accumulators. `add`, `addAll` and `merge` should be fluent. Do not expose mutable sketch storage. Do not add a generic sketch SPI until a second algorithm needs the same stable contract.

## 8. Validation required

- Verify the Welford residual-row identity against exact centered scatter.
- Verify the correction row against batch concatenation for different worker partitions.
- Verify FD compression satisfies PSD ordering and the covariance bound on deterministic fixtures.
- Verify the merge theorem numerically across two-way and multi-level merge trees.
- Verify sketch storage remains bounded independently of observation count.
- Test rank-deficient, repeated-spectrum, highly scaled, constant-feature and non-finite inputs.
- Test k < ell ≤ d, invalid dimensions, empty/singleton partitions and repeated compression.
- Compare top-k subspaces using principal angles when eigenvalues are clustered.
- Measure approximation error as ell varies; do not infer theorem validity from one happy-path fixture.
- Test both the buffered compression path and finalization of a partially filled buffer.

## 9. Reference

M. Ghashami, E. Liberty, J. M. Phillips and D. P. Woodruff, “Frequent Directions: Simple and Deterministic Matrix Sketching,” SIAM Journal on Computing 45(5), 2016. The paper specifies the covariance/projection bounds, the buffered 2ell-row implementation, and the merge procedure.

- https://arxiv.org/abs/1501.01711
- https://doi.org/10.1137/15M1009718

## 10. Implementation decision

Proceed with a focused prototype in the existing classical-ML module. Keep exact-covariance streaming PCA as the exact-statistics path. Expose Frequent Directions as an explicitly approximate alternative with separate configuration, diagnostics and tests. Do not claim stronger worst-case update latency than the chosen buffered algorithm provides.

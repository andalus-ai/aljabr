# Streaming PCA: Numerical Stability and Algorithm Selection

**Status:** Implementation guidance  
**Scope:** `aljabr-classical-ml` batch and streaming PCA  
**Precision baseline:** IEEE 754 binary64

## 1. Two different factorization paths

Batch `PrincipalComponentAnalysis` centers (and optionally standardizes) the observation matrix (X), then computes its singular value decomposition:

```text
X = U Σ Vᵀ
```

Streaming `StreamingPrincipalComponentAnalysis` does not retain observations. It accumulates mergeable online means and co-moments, then computes an eigendecomposition of the sample covariance:

```text
C = Xᵀ X / (n - 1)
```

Both paths expose the same fitted-model contract: component directions, scores, inverse transform, explained-variance ratios and rank diagnostics. They do not have identical numerical stability.

## 2. Covariance squares the spectral condition number

For centered (X), the non-zero eigenvalues of (X^T X) are the squared singular values of (X):

```text
λᵢ(C) = σᵢ(X)² / (n - 1)
κ₂(C) = κ₂(X)²
```

Consequently, a weak singular direction can be rounded away while forming or diagonalizing covariance, even when direct SVD of (X) could still resolve it. In binary64, this becomes a concern as singular-value ratios approach the square root of machine precision (roughly 1e-8); this is an order-of-magnitude warning, not a hard cutoff. Actual behavior also depends on dimensions, data distribution, accumulation order and the eigensolver.

Online Welford-style accumulation improves mean and covariance accumulation stability. It does not remove the conditioning penalty inherent in representing PCA through covariance.

## 3. Choosing the algorithm

| Requirement | Preferred path | Reason |
|---|---|---|
| Retain no observations; bounded state per feature | Streaming PCA | Stores means and a feature-by-feature co-moment matrix |
| Merge worker-local accumulators | Streaming PCA | Uses the parallel co-moment merge identity |
| Resolve weak components in ill-conditioned data | Batch PCA | Direct SVD avoids explicitly squaring the spectrum |
| High confidence in numerical rank near a cutoff | Batch PCA | Rank is assessed from the direct singular spectrum |
| Repeated or nearly repeated eigenvalues | Compare subspaces, not individual vectors | A basis inside a clustered eigenspace is not unique |

Feature standardization can make feature units comparable. It does not fix near-collinearity or recover directions lost to covariance formation. Likewise, choosing a smaller explicit `Tolerance` changes the rank cutoff applied to the computed spectrum; it cannot reconstruct information that has already rounded to zero.

## 4. Interpreting component comparisons

- A component vector and its negation represent the same one-dimensional subspace. PCA applies a deterministic sign convention, but this does not make a repeated eigenspace's basis unique.
- For separated eigenvalues, compare corresponding directions using absolute dot products or principal angles.
- For clustered eigenvalues, compare the span of the cluster (for example, via principal angles or projection matrices), not column-by-column vector equality.
- Streaming merge order can cause small floating-point differences. The accumulator is mergeable, not bitwise order-independent.

## 5. Practical validation

When validating a streaming PCA change:

1. Include well-separated spectra and verify batch/streaming agreement.
2. Include near-degenerate spectra and measure subspace agreement as the spectral gap narrows.
3. Include rank-deficient and nearly rank-deficient inputs.
4. Vary observation order and worker partition/merge order.
5. Check explained variance, numerical rank, condition diagnostics, and reconstruction error together.
6. Keep a direct-SVD batch result as the reference when studying weak singular directions.

Do not assert universal batch/streaming parity for near-degenerate spectra. The expected stability difference is algorithmic, not necessarily an implementation defect.

## 6. Future algorithm options

If a no-retention API must also preserve weak singular directions better than covariance PCA, it needs a different streaming representation (for example, an incremental or sketch-based SVD), not a smaller covariance eigensolver tolerance. Such an algorithm should be introduced as a separately named strategy with explicit approximation/error guarantees and its own merge semantics. Do not silently replace the current exact-covariance accumulator with a sketch or imply that it has the same guarantees.

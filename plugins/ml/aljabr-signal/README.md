# Aljabr Signal

Reusable, dependency-free spectral-analysis primitives: the discrete Fourier transform
(complex and real-input, any length) and standard tapering windows.

This is an optional module. It depends on nothing but the JDK, so audio front ends,
spectral features and scientific code can share one canonical, tested transform instead
of each carrying a private copy.

## API

- `FastFourierTransform`: a reusable, immutable, thread-safe plan for the forward and
  inverse DFT of one fixed length, in place on separate real/imaginary arrays.
- `RealFastFourierTransform`: the same for real input, returning the non-redundant
  `n/2 + 1` bins (`numpy.fft.rfft` / `irfft` conventions).
- `Windows`: `rectangular`, `hann`, `hamming` and `blackman`, in symmetric or periodic form.

```java
FastFourierTransform plan = FastFourierTransform.of(400);   // any length >= 1
double[] re = ..., im = ...;                                  // length 400
plan.forward(re, im);                                         // exp(-2*pi*i*j*k/n), unnormalized
plan.inverse(re, im);                                         // exp(+...), scaled by 1/n

RealFastFourierTransform real = RealFastFourierTransform.of(512);
double[] window = Windows.hann(512, true);                    // periodic, for STFT frames
double[] bandRe = new double[real.spectrumSize()], bandIm = new double[real.spectrumSize()];
real.forward(frame, bandRe, bandIm);                          // 257 bins
```

## Algorithm record

| | `FastFourierTransform` | `RealFastFourierTransform` | `Windows` |
|---|---|---|---|
| Maturity | Experimental | Experimental | Experimental |
| Purpose / input | Complex DFT of length `n >= 1` | DFT of `n` real samples | Tapering windows of length `n >= 1` |
| Method | Iterative radix-2 decimation in time for powers of two; Bluestein chirp-z over a power-of-two convolution otherwise. Both `O(n log n)` | Even `n`: pack into a complex sequence of length `n/2`, one complex transform, unscramble (about 2x faster). Odd `n`: full complex transform | Cosine-sum windows evaluated with octant-reduced angles |
| Conventions | Forward `exp(-2*pi*i*j*k/n)`, unnormalized; inverse `exp(+...)`, `1/n`; same as numpy | Same as `numpy.fft.rfft` / `irfft` | Symmetric = `numpy.hanning` etc.; periodic = symmetric of `n + 1`, last sample dropped (`scipy.signal.get_window` default) |
| Validation | Non-null arrays of the plan length; size positive and plannable | Non-null arrays of the stated lengths; size positive | Positive length |
| Not validated | Finite values (NaN/infinity propagate) | Finite values | n/a |
| Determinism / resources | Pure Java, deterministic, no native code. Plan memory `O(n)` (`O(2n)` for Bluestein). A plan is immutable and shareable; each Bluestein call allocates its own `O(n)` scratch | As the complex plan | Allocates the result only |
| Diagnostics | None beyond argument errors | None | None |

### Accuracy

Twiddle factors and chirps are evaluated directly from octant-reduced angles (exact at
multiples of `pi/4`), not by the usual `w *= step` recurrence, whose error grows with
the transform length. Measured against `numpy.fft` (numpy 2.5.4) on 44 sizes from 1 to
131 072, the relative L2 error of `FastFourierTransform` and `RealFastFourierTransform`
stays at or below `7e-16` with essentially no growth in `n`. The two private FFTs this
module is intended to replace, run on identical inputs, reached `2e-14` at `n = 400`,
`1.4e-12` at `n = 30 000` and `3.7e-12` at `n = 100 000`. The measurements were taken
with a throwaway harness and are not part of the test suite; the tests assert the
bounds listed below.

### Reference tests

- numpy reference vectors (complex FFT for `n = 5, 6, 7, 12`; `rfft`/`irfft` for `n = 7, 12`;
  `numpy.hanning/hamming/blackman`).
- A direct `O(n^2)` DFT with exact modular angle reduction for 34 sizes up to 1024,
  asserted to `2e-15` relative error.
- Closed forms and identities: exact results for `[1, 2, 3, 4]`, constants and impulses;
  single-peak tones; Parseval; linearity; the shift theorem; the circular-convolution
  theorem; conjugate symmetry; forward/inverse round trips; a prime length (`30 011`)
  checked bin by bin; concurrent use of one plan.
- Twiddles checked against 40-digit mpmath values and for exactness at quarter and
  eighth turns.

### Known limitations

- Non-power-of-two lengths use Bluestein, which performs one forward and one inverse
  power-of-two transform of length between `2n` and `4n` per call (the kernel's transform
  is precomputed in the plan), so it is several times slower than a power-of-two length
  of similar size and slower than a mixed-radix algorithm would be. Choose power-of-two
  lengths when you can. Small prime factors are not specialized.
- One-dimensional only; no multi-dimensional transforms, no in-place real-to-halfcomplex
  packing, no DCT/DST, and no streaming/overlap-add helpers yet.
- No SIMD, multi-threading or native acceleration. No performance claims are made; the
  module has no benchmarks yet.
- Not validated against external Java FFT libraries (for example JTransforms or Hipparchus);
  see the framework scope document on adapters versus in-repo implementations.

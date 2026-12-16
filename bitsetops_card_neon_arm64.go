//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// The two functions below are implemented in bitsetops_card_neon_arm64.s using
// NEON (Advanced SIMD). They are the arm64 counterpart of the Card entry points
// in bitsetops_avx512_amd64.go: they write dst[i] = a[i] op b[i] and return the
// population count of what they wrote, so a container operation that needs the
// new bitmap and its cardinality (orBitmap, andBitmap) makes one pass over the
// container instead of writing it and counting it again.
//
// NEON is mandatory in the ARMv8-A baseline that every arm64 CPU implements, so
// — unlike the amd64 AVX-512 path, which is gated on a CPUID feature check —
// nothing here has to be probed at runtime. useNEON (popcnt_neon_arm64.go) still
// governs the dispatch so that tests can exercise the portable path on arm64, as
// it does for the popcount kernels.

//go:noescape
func orCardSliceNEON(dst, a, b []uint64) uint64

//go:noescape
func andCardSliceNEON(dst, a, b []uint64) uint64

// neonCardMinWords is the shortest slice worth a call into the fused kernels.
// Their main loop consumes 8 words per pass, and every pass also feeds a vector
// accumulator that has to be drained into scalar counters before the count can be
// returned, so the early words cost more here than they do for the plain writes:
// the threshold has to be measured for these kernels, not copied from
// neonWordsPerIteration. BenchmarkOrCardSlice{Kernel,Portable} (label
// card-neon-5) has the portable loop ahead at 8 words (4.89 ns against the
// kernel's 5.06) and level at 9 — but that row runs the loop inlined into its own
// benchmark, which is not how the dispatcher reaches it. The comparison the
// dispatcher can actually make is its own A/B (label card-neon-8: this branch with
// the guard removed, against this branch with it), and there the kernel is ahead at
// both lengths: 5.08 ns against 5.16 at 8 words, 5.36 against 5.67 at 9. Below 8
// the guard wins every length (4.64 ns against 5.66 at 7, 1.73 against 3.58 at 1),
// so the plain and the fused kernels land on the same number, by measurements taken
// separately. A bitmap container is always 1024 words, so the container code does
// not go this way.
const neonCardMinWords = 8

func orCardSlice(dst, a, b []uint64) uint64 {
	if useNEON && len(dst) >= neonCardMinWords {
		return orCardSliceNEON(dst, a, b)
	}
	return orCardSliceGo(dst, a, b)
}

func andCardSlice(dst, a, b []uint64) uint64 {
	if useNEON && len(dst) >= neonCardMinWords {
		return andCardSliceNEON(dst, a, b)
	}
	return andCardSliceGo(dst, a, b)
}

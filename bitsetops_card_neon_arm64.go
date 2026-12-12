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

func orCardSlice(dst, a, b []uint64) uint64 {
	if useNEON {
		return orCardSliceNEON(dst, a, b)
	}
	return orCardSliceGo(dst, a, b)
}

func andCardSlice(dst, a, b []uint64) uint64 {
	if useNEON {
		return andCardSliceNEON(dst, a, b)
	}
	return andCardSliceGo(dst, a, b)
}

//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// The four functions below are implemented in bitsetops_neon_arm64.s using NEON
// (Advanced SIMD). They are the arm64 counterpart of the plain word writes in
// bitsetops_avx512_amd64.go. NEON is mandatory in the ARMv8-A baseline that
// every arm64 CPU implements, so — unlike the amd64 AVX-512 path, which is gated
// on a CPUID feature check — nothing here has to be probed at runtime. useNEON
// (popcnt_neon_arm64.go) still governs the dispatch so that tests can exercise
// the portable path on arm64, as it does for the popcount kernels.
//
// The Card variants are not here: they have their own kernel and dispatch in
// bitsetops_card_neon_arm64.go, and the portable implementations they fall back
// to are in bitsetops_generic_card.go.

//go:noescape
func orSliceNEON(dst, a, b []uint64)

//go:noescape
func andSliceNEON(dst, a, b []uint64)

//go:noescape
func xorSliceNEON(dst, a, b []uint64)

//go:noescape
func andNotSliceNEON(dst, a, b []uint64)

func orSlice(dst, a, b []uint64) {
	if useNEON {
		orSliceNEON(dst, a, b)
		return
	}
	orSliceGo(dst, a, b)
}

func andSlice(dst, a, b []uint64) {
	if useNEON {
		andSliceNEON(dst, a, b)
		return
	}
	andSliceGo(dst, a, b)
}

func xorSlice(dst, a, b []uint64) {
	if useNEON {
		xorSliceNEON(dst, a, b)
		return
	}
	xorSliceGo(dst, a, b)
}

func andNotSlice(dst, a, b []uint64) {
	if useNEON {
		andNotSliceNEON(dst, a, b)
		return
	}
	andNotSliceGo(dst, a, b)
}

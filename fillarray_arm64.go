//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// The arm64 decoder for bitmap-container-to-array conversion, implemented in
// fillarray_sve_arm64.s. It is additive: useSVEFillArray says whether the SVE
// kernels may run, and every caller falls back to the bounds-checked scalar
// loop when a kernel returns false.
//
// useSVEFillArray is the arm64 counterpart of useVectorFill (see
// fillbits_vbmi2_amd64.go), which on this target is the compile-time constant
// false from fillbits_generic.go. It is a variable, not a constant, so tests
// can run both the scalar and the SVE path on hardware that has SVE. x/sys/cpu
// checks that the operating system enables SVE state, so the kernels are
// reached only where the instructions are legal.
var useSVEFillArray = hasSVE

// Each kernel returns false, without writing past the end of container, when
// the values do not fit in container. The caller then runs the scalar loop,
// which panics at the slice bound. This mirrors the contract of the amd64
// kernels in fillarray_vbmi2_amd64.s.
//
//go:noescape
func fillArrayVector(bitmap []uint64, container []uint16) bool

// fillArraySkipVector is the counterpart of the amd64 kernel of that name,
// which skips runs of empty words and is chosen by the caller for a sparse
// container. The SVE kernel derives its strategy from the length of the
// destination, which says the same thing more directly, so both call sites use
// it; it is a separate name because that is how the amd64 side is arranged, and
// because a container that is nearly empty may want a kernel of its own later.
func fillArraySkipVector(bitmap []uint64, container []uint16) bool {
	return fillArrayVector(bitmap, container)
}

// The AND, ANDNOT and XOR decoders are not vectorized on this target yet; they
// return false so that their callers use the scalar loop, exactly as the
// generic build does.
func fillArrayANDVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return false
}

func fillArrayANDNOTVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return false
}

func fillArrayXORVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return false
}

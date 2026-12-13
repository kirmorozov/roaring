//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// The arm64 decoders for combining two bitmap containers into an array
// container, implemented in fillarray_ops_sve_arm64.s. They are additive:
// useSVEFillArray says whether the SVE kernels may run, and every caller falls
// back to the bounds-checked scalar loop when a kernel returns false.
//
// useSVEFillArray is the arm64 counterpart of useVectorFill (see
// fillbits_vbmi2_amd64.go), which on this target is the compile-time constant
// false from fillbits_generic.go. It is a variable, not a constant, so tests
// can run both the scalar and the SVE path on hardware that has SVE. x/sys/cpu
// checks that the operating system enables SVE state, so the kernels are
// reached only where the instructions are legal.
var useSVEFillArray = hasSVE

// The three decoders are one kernel that differs only in the instruction that
// combines a pair of words, which has to be fixed to be one instruction; op
// says which one the kernel should walk with.
const (
	opsAnd = iota
	opsAndNot
	opsXor
)

// Each kernel returns false, without writing past the end of container, when
// the values do not fit in container. The caller then runs the scalar loop,
// which panics at the slice bound. This mirrors the contract of the amd64
// kernels in fillarray_vbmi2_amd64.s.
//
//go:noescape
func fillArrayOpsVector(bitmap1, bitmap2 []uint64, container []uint16, op int) bool

func fillArrayANDVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return fillArrayOpsVector(bitmap1, bitmap2, container, opsAnd)
}

func fillArrayANDNOTVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return fillArrayOpsVector(bitmap1, bitmap2, container, opsAndNot)
}

func fillArrayXORVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return fillArrayOpsVector(bitmap1, bitmap2, container, opsXor)
}

// Decoding one bitmap container into an array container is a separate
// optimization, so its kernels are not part of this file's build; the generic
// stubs in fillarray_generic.go stand in, which is what the other
// non-amd64 builds use.
func fillArrayVector(bitmap []uint64, container []uint16) bool { return false }

func fillArraySkipVector(bitmap []uint64, container []uint16) bool { return false }

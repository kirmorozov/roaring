//go:build (!amd64 && !arm64) || appengine || (arm64 && gccgo)
// +build !amd64,!arm64 appengine arm64,gccgo

package roaring

// On these targets useVectorFill is a compile-time constant false, so the
// branches that would reach these functions are eliminated and none of them is
// ever executed. They exist so that the shared call sites in bitmapcontainer.go
// and util.go compile. Each returns false, so that a caller that did reach one
// would fall back to its scalar loop.
//
// useSVEFillArray is the matching gate for the arm64 SVE decoders (see
// fillarray_arm64.go); here it is constant false, so their call sites are
// eliminated too. The amd64 decoders are gated by useVectorFill instead.
const useSVEFillArray = false

func fillArrayVector(bitmap []uint64, container []uint16) bool {
	return false
}

func fillArraySkipVector(bitmap []uint64, container []uint16) bool {
	return false
}

func fillArrayANDVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return false
}

func fillArrayANDNOTVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return false
}

func fillArrayXORVector(container []uint16, bitmap1, bitmap2 []uint64) bool {
	return false
}

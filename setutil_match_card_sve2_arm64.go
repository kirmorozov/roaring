//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// sve2Block is the number of elements one SVE2 MATCH block compare covers.
// MATCH compares within the 128-bit segments of a vector, so it is 8 halfwords
// at every vector length. The kernel declines a pair whose sets are shorter
// than this, and the caller then merges the whole pair in Go.
const sve2Block = 8

// SVE2 kernels for the set operations array containers run on their sorted
// []uint16 content (up to 4096 values). They live in
// setutil_match_card_sve2_arm64.s and use SVE2 MATCH, so they need the hasSVE2
// tier: Graviton 3 (SVE without SVE2), NEON-only arm64, gccgo, appengine and
// every other architecture keep the Go merge (see
// setutil_match_card_sve2_generic.go).

// sve2IntersectCard walks two sorted, duplicate-free sets 8 elements at a time
// with the SVE2 MATCH kernel — sorted and duplicate-free is the invariant
// arrayContainer keeps for its content — and returns the number of shared
// elements it counted together with the indices it stopped at. Everything below
// the block boundary, which the walk cannot reach, is the caller's to merge with
// localintersect2by2Cardinality.
//
// A negative index says the kernel did not run: the CPU has no SVE2, or one of
// the sets is shorter than a block, both of which the kernel checks itself. The
// caller then merges the whole pair with the Go implementation, which stays the
// reference and the fallback. The kernel is called directly, with no Go wrapper
// in between, so dispatching to it costs exactly the call it replaces.
//
//go:noescape
func sve2IntersectCard(set1, set2 []uint16) (count, i, j int)

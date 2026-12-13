//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// sve2XorBlock is the number of elements one SVE2 MATCH block compare covers.
// MATCH compares within the 128-bit segments of a vector, so it is 8 halfwords
// at every vector length. The kernel refuses a pair whose sets are shorter than
// this, and the caller then merges the whole pair in Go.
const sve2XorBlock = 8

// sve2XorMinSet is how few elements a set can have before the walk stops being
// worth an attempt at all: four blocks. The kernel has to load both blocks and
// compare their ranges before it can tell whether the pair is one it can decide,
// and that fixed cost — the tier check, the two bound computations and one block
// compare, about three nanoseconds on the X925 — is a third of the whole
// operation at eight elements a side and a seventh at sixteen, while a pair that
// small is at most two blocks of work for the merge. From four blocks the same
// attempt is under one percent of the operation, and it is what buys the
// eight-at-a-time walk on the shapes that pay for it.
//
// The question is asked in Go, where the compiler can fold it into the caller,
// rather than in the kernel, where finding out the answer already costs the call.
const sve2XorMinSet = 4 * sve2XorBlock

// sve2XorWorthTrying reports whether a pair is big enough that the block walk is
// worth an attempt. The tier itself is not checked here: the kernel checks it, so
// that a machine without SVE2 pays the same two comparisons as one that has it.
func sve2XorWorthTrying(set1, set2 []uint16) bool {
	return len(set1) >= sve2XorMinSet && len(set2) >= sve2XorMinSet
}

// sve2ExclusiveUnion writes the elements that are in one of the two sets and
// not in both — both sorted and duplicate-free, the invariant arrayContainer
// keeps for its content — to the front of buffer, using the SVE2 MATCH block
// walk described in setutil_xor_sve2_arm64.s.
//
// It returns how many elements it wrote and the indices it stopped at: the
// caller finishes by merging set1[i:] with set2[j:], which is what the block
// walk cannot do on its own. A negative index says the kernel did not run, or
// ran without deciding any block, and the caller then merges the whole pair
// with the Go implementation.
//
// buffer is written by the caller that owns it: xorArray hands over a fresh
// container's content, whose length is zero and whose capacity is the number of
// elements the two sets have together, which is more than enough room — the
// kernel never writes more elements than the ones it has consumed. Unlike the
// intersection kernels, no caller hands this one a set to overwrite in place,
// so the write cursor only ever moves forward through fresh room.
//
//go:noescape
func sve2ExclusiveUnion(set1, set2 []uint16, buffer []uint16) (pos, i, j int)

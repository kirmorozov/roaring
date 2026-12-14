//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// sve2DiffBlock is the number of elements one SVE2 MATCH block compare covers.
// MATCH compares within the 128-bit segments of a vector, so it is 8 halfwords
// at every vector length. The kernel refuses a pair whose sets are shorter than
// this, and the caller then merges the whole pair in Go.
const sve2DiffBlock = 8

// sve2DifferenceWorthTrying asks, in Go where the compiler can fold the answer
// into the caller, the question the kernel would otherwise have to be called to
// answer: whether there is a whole block on each side at all. It is the kernel's
// own refusal, one compare per set, so a pair too small to be a block never pays
// for the call. The tier itself is not checked here: the kernel checks it, so
// that a machine without SVE2 pays the same two comparisons as one that has it.
//
// The threshold is one block, not the four the symmetric-difference kernel uses:
// eight elements against eight is exactly one MATCH compare, and the measured
// rows — n8 −17 %, n16 −50 % — are won at that size, so a larger threshold would
// throw the win away rather than save anything.
//
// Off this build tag the same name resolves to a stub that answers false, so the
// hook is not compiled at all and difference becomes the function master writes.
func sve2DifferenceWorthTrying(set1, set2 []uint16) bool {
	return len(set1) >= sve2DiffBlock && len(set2) >= sve2DiffBlock
}

// sve2DiffShuffle[m] is the lane order that packs the survivors of an
// eight-element block to its front: entry j names the lane the j-th output
// element comes from, and 8 — a lane no block uses, which the table lookup
// reads as zero — stands for "nothing here". The kernel indexes it with the
// 8-bit mask of surviving lanes, which is what SVE offers in place of x86's
// PEXT/PSHUFB: a predicated store leaves holes, and COMPACT has no halfword
// form, so the survivors have to be permuted instead of compressed.
var sve2DiffShuffle [256][8]uint16

// sve2DiffPow holds 1<<lane per lane. Selected by the survivor predicate and
// summed with UADDV it turns that predicate into the index above.
var sve2DiffPow [8]uint16

func init() {
	for m := range sve2DiffShuffle {
		next := 0
		for lane := 0; lane < sve2DiffBlock; lane++ {
			if m>>lane&1 != 0 {
				sve2DiffShuffle[m][next] = uint16(lane)
				next++
			}
		}
		// Lanes past the survivors name a lane no block has, which the table
		// lookup reads as zero.
		for ; next < sve2DiffBlock; next++ {
			sve2DiffShuffle[m][next] = sve2DiffBlock
		}
	}
	for lane := range sve2DiffPow {
		sve2DiffPow[lane] = 1 << lane
	}
}

// sve2Difference writes the elements of set1 that are not in set2 to the front
// of buffer — both sets sorted and duplicate-free, the invariant arrayContainer
// keeps for its content — using the SVE2 MATCH block walk described in
// setutil_difference_sve2_arm64.s.
//
// It returns how many elements it wrote and the indices it stopped at: the
// caller finishes by merging set1[i:] with set2[j:], which is what the block
// walk cannot do on its own. A negative index says the kernel did not run, or
// ran without deciding any block, and the caller then merges the whole pair with
// the Go implementation.
//
// buffer has to have room for all of set1 — its length may be zero, as it is for
// a fresh container's content — and the kernel may write a full block's worth at
// the write cursor, so up to eight elements past what it reports as written.
// That stays inside the room because the write cursor never gets ahead of the
// read cursor (pos <= i, and the block being written ends at or before the end
// of set1), which is also what makes the in-place use in iandNotArray, where
// buffer is set1 itself, safe.
//
//go:noescape
func sve2Difference(set1, set2 []uint16, buffer []uint16) (pos, i, j int)

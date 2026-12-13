//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// sve2IntersectBlock is the number of elements one SVE2 MATCH block compare
// covers. MATCH compares within the 128-bit segments of a vector, so it is 8
// halfwords at every vector length. The kernel refuses a pair whose sets are
// shorter than this, and the caller then merges the whole pair in Go.
const sve2IntersectBlock = 8

// sve2IntersectShuffle[m] is the lane order that packs the matched lanes of an
// eight-element block to its front: entry j names the lane the j-th output
// element comes from, and 8 — a lane no block uses, which the table lookup reads
// as zero — stands for "nothing here". The kernel indexes it with the 8-bit mask
// of matched lanes, which is what SVE offers in place of x86's PEXT/PSHUFB: a
// predicated store leaves holes, and COMPACT has no halfword form, so the
// survivors have to be permuted instead of compressed.
var sve2IntersectShuffle [256][8]uint16

// sve2IntersectPow holds 1<<lane per lane. Selected by the match predicate and
// summed with UADDV it turns that predicate into the index above.
var sve2IntersectPow [8]uint16

func init() {
	for m := range sve2IntersectShuffle {
		next := 0
		for lane := 0; lane < sve2IntersectBlock; lane++ {
			if m>>lane&1 != 0 {
				sve2IntersectShuffle[m][next] = uint16(lane)
				next++
			}
		}
		// Lanes past the survivors name a lane no block has, which the table
		// lookup reads as zero.
		for ; next < sve2IntersectBlock; next++ {
			sve2IntersectShuffle[m][next] = sve2IntersectBlock
		}
	}
	for lane := range sve2IntersectPow {
		sve2IntersectPow[lane] = 1 << lane
	}
}

// sve2Intersect writes the elements the two sets have in common to the front of
// buffer — both sorted and duplicate-free, the invariant arrayContainer keeps
// for its content — using the SVE2 MATCH block walk described in
// setutil_intersect_sve2_arm64.s.
//
// It returns how many elements it wrote and the indices it stopped at: the caller
// finishes by merging set1[i:] with set2[j:], which is what the block walk cannot
// do on its own. A negative index says the kernel did not run, or ran without
// deciding any block, and the caller then merges the whole pair with the Go
// implementation. The walk also stops early, on those terms, when it has compared
// sixteen blocks' worth of pairs without writing anything: a pair with little in
// common is cheaper to merge than to walk, and the two rows of the benchmark that
// measure exactly that are what the rule is for.
//
// buffer is written by the caller that owns it: andArray hands over a fresh
// container's content, whose length is zero and whose capacity is the number of
// elements the two sets can have in common at most, and iandArray hands over set1
// itself. The kernel writes no further than the number of elements it has
// matched, so it stays inside that room, and never past the end of the block of
// set1 it currently holds in registers, which is what makes the in-place use
// safe.
//
//go:noescape
func sve2Intersect(set1, set2 []uint16, buffer []uint16) (pos, i, j int)

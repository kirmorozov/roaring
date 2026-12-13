//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

// sve2Union2by2Cardinality counts the union of the two sets with the MATCH
// kernel of the intersection: for two sets, the union is both of them together
// minus what they have in common, and counting what they have in common is the
// one question that kernel answers without writing anything. The scalar merge
// walks both sets element by element either way; this walks them eight at a
// time.
//
// It reports ok=false, and the caller counts the merge the plain way, whenever
// the kernel would not pay for itself: without SVE2, or with either set shorter
// than two MATCH blocks. Below that the plain merge is one short walk over the
// two sets, and this route is that walk's checks plus a dispatch to the
// intersection dispatcher plus the kernel — measurably slower on the shortest
// pair the benchmarks run, and faster from two blocks up, where eight elements
// at a time starts to outweigh the walk. The size check belongs here rather than
// with the tier check, because it is about what the route costs, not about what
// the machine can do.
//
// The decision and the count are two functions, and this one is the one that is
// inlined into the caller: a pair the kernel turns down has to cost the merge
// nothing beyond the handful of comparisons below, which it only does if no
// call is made at all.
//
// Both sets are sorted and free of duplicates, the invariant arrayContainer
// keeps for its content, which is what makes the identity hold: an element the
// two sets share is counted twice by len(set1)+len(set2) and once by the
// intersection, so subtracting leaves it counted once.
//
//go:inline
func sve2Union2by2Cardinality(set1, set2 []uint16) (n int, ok bool) {
	// The lengths first and the tier last: the two lengths are already in
	// registers at the call site, so a pair too short for the route never loads
	// hasSVE2 at all, and a pair the machine cannot serve costs one load.
	if len(set1) < 2*sve2Block || len(set2) < 2*sve2Block || !hasSVE2 {
		return 0, false
	}
	return sve2UnionCardCount(set1, set2), true
}

// sve2UnionCardCount counts the union through the intersection kernel, for a
// pair the gate above has accepted. It stays out of that function's inlined
// body on purpose: the gate is what a pair the kernel turns down has to pay, and
// inlining the walk to the kernel into it would make even the refusal cost a
// call.
//
//go:noinline
func sve2UnionCardCount(set1, set2 []uint16) int {
	return len(set1) + len(set2) - intersection2by2Cardinality(set1, set2)
}

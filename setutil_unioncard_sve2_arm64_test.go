//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"testing"
)

// Tests for counting the union of two arrays with the SVE2 MATCH kernel of the
// intersection. They run at every tier the machine has (see withSetUtilTiers),
// so the kernel route and the portable merge have to agree everywhere, and both
// against setUtilUnionRef, which builds the sorted union and shares no code with
// either route.

func setUtilUnionCardRef(s1, s2 []uint16) int { return len(setUtilUnionRef(s1, s2)) }

func TestSetUtilSVE2UnionCardinality(t *testing.T) {
	pairs := setUtilTestPairs()
	r := rand.New(rand.NewSource(20261213))
	iters := 20000
	if testing.Short() {
		iters = 1000
	}
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilUnionCardRef(p[0], p[1])
			if got := union2by2Cardinality(p[0], p[1]); got != want {
				t.Errorf("case %d: sizes %d,%d: union2by2Cardinality gave %d, want %d",
					i, len(p[0]), len(p[1]), got, want)
			}
		}
		for it := 0; it < iters; it++ {
			s1, s2 := setUtilRandPair(r)
			want := setUtilUnionCardRef(s1, s2)
			if got := union2by2Cardinality(s1, s2); got != want {
				t.Fatalf("iteration %d: sizes %d,%d: union2by2Cardinality gave %d, want %d",
					it, len(s1), len(s2), got, want)
			}
		}
	})
}

// TestSetUtilSVE2UnionCardinalityKernel checks the route itself rather than the
// dispatcher: it must stand down without SVE2 and for a pair too short for two
// blocks to pay for, because for those the plain merge is one walk and the
// kernel route is three.
func TestSetUtilSVE2UnionCardinalityKernel(t *testing.T) {
	pairs := setUtilTestPairs()
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()

	hasSVE2 = false
	for _, p := range pairs {
		want := setUtilUnionCardRef(p[0], p[1])
		if n, ok := sve2Union2by2Cardinality(p[0], p[1]); ok || n != 0 {
			t.Fatalf("route engaged with hasSVE2 off (sizes %d,%d): %d,%v", len(p[0]), len(p[1]), n, ok)
		}
		if got := union2by2Cardinality(p[0], p[1]); got != want {
			t.Fatalf("plain merge disagrees with the reference (sizes %d,%d): %d, want %d", len(p[0]), len(p[1]), got, want)
		}
	}
	if !saved {
		t.Skip("machine has no SVE2")
	}
	hasSVE2 = true
	for i, p := range pairs {
		want := setUtilUnionCardRef(p[0], p[1])
		n, ok := sve2Union2by2Cardinality(p[0], p[1])
		if len(p[0]) < 2*sve2Block || len(p[1]) < 2*sve2Block {
			// Below two blocks the route costs more than the walk it saves, so it
			// has to stand down and let the merge count.
			if ok {
				t.Errorf("case %d: route took a pair shorter than two blocks (%d,%d)", i, len(p[0]), len(p[1]))
			}
			continue
		}
		if !ok {
			t.Errorf("case %d: route declined a pair of %d and %d", i, len(p[0]), len(p[1]))
			continue
		}
		if n != want {
			t.Errorf("case %d: sizes %d,%d: route counted %d, want %d", i, len(p[0]), len(p[1]), n, want)
		}
	}
}

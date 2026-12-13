//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"testing"
)

// Tests for the SVE2 MATCH kernel behind intersection2by2Cardinality. They run
// at every tier the machine has (see withSetUtilTiers) and compare against a
// lookup-table reference that shares no code with either implementation, so a
// kernel and the Go merge it replaces have to agree everywhere.

func TestSetUtilSVE2IntersectCardinality(t *testing.T) {
	pairs := setUtilTestPairs()
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilCardRef(p[0], p[1])
			if got := intersection2by2Cardinality(p[0], p[1]); got != want {
				t.Errorf("case %d: sizes %d,%d: intersection2by2Cardinality = %d, want %d",
					i, len(p[0]), len(p[1]), got, want)
			}
			if got := intersection2by2Cardinality(p[1], p[0]); got != want {
				t.Errorf("case %d: sizes %d,%d reversed: got %d, want %d",
					i, len(p[1]), len(p[0]), got, want)
			}
		}
	})
}

// TestSetUtilSVE2MatchCardKernel drives the kernel rather than the dispatcher,
// so the tail hand-off is covered too: the indices it reports have to be ones
// the caller can finish the merge from, and the tier gate has to keep the
// kernel off when SVE2 is not available or a set is shorter than a block.
func TestSetUtilSVE2MatchCardKernel(t *testing.T) {
	pairs := setUtilTestPairs()
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()

	hasSVE2 = false
	for _, p := range pairs {
		if count, i, j := sve2IntersectCard(p[0], p[1]); i >= 0 || j >= 0 || count != 0 {
			t.Fatalf("kernel engaged with hasSVE2 off (sizes %d,%d): %d,%d,%d", len(p[0]), len(p[1]), count, i, j)
		}
	}
	if !saved {
		t.Skip("machine has no SVE2")
	}
	hasSVE2 = true
	for i, p := range pairs {
		if len(p[0]) < sve2Block || len(p[1]) < sve2Block {
			// The kernel checks the block length itself and declines with
			// negative indices, which sends the caller to the Go merge for
			// the whole pair.
			if count, x, y := sve2IntersectCard(p[0], p[1]); x >= 0 || y >= 0 || count != 0 {
				t.Errorf("case %d: kernel took sets shorter than a block (%d,%d,%d)", i, count, x, y)
			}
			continue
		}
		count, x, y := sve2IntersectCard(p[0], p[1])
		if x < 0 || y < 0 {
			t.Fatalf("case %d: kernel declined usable sets", i)
		}
		if x < 0 || x > len(p[0]) || y < 0 || y > len(p[1]) {
			t.Fatalf("case %d: kernel stopped outside the sets at %d,%d", i, x, y)
		}
		// What the kernel counted plus what the merge finds from where it
		// stopped has to be the whole answer: an index pair the caller cannot
		// finish from would show up here.
		got := count + localintersect2by2Cardinality(p[0][x:], p[1][y:])
		if want := setUtilCardRef(p[0], p[1]); got != want {
			t.Errorf("case %d: kernel counted %d up to (%d,%d) plus %d in the tail, want %d",
				i, count, x, y, got-count, want)
		}
	}
}

// TestSetUtilSVE2MatchCardRandomized is the fuzz-shaped check that runs as an
// ordinary test, so it also runs on the arm64 machine that executes the
// kernel: random sizes, random overlap, both tiers, against the reference.
func TestSetUtilSVE2MatchCardRandomized(t *testing.T) {
	iters := 20000
	if testing.Short() {
		iters = 1000
	}
	withSetUtilTiers(t, func(t *testing.T) {
		r := rand.New(rand.NewSource(20261211))
		for it := 0; it < iters; it++ {
			a, b := setUtilRandPair(r)
			want := setUtilCardRef(a, b)
			if got := intersection2by2Cardinality(a, b); got != want {
				t.Fatalf("sizes %d,%d: cardinality %d, want %d", len(a), len(b), got, want)
			}
		}
	})
}

// TestSetUtilSVE2MatchCardAgainstGo pins the two tiers to each other on 20000
// random pairs: any difference between them is a kernel bug, not a difference
// between two references.
func TestSetUtilSVE2MatchCardAgainstGo(t *testing.T) {
	if !hasSVE2 {
		t.Skip("machine has no SVE2")
	}
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()
	r := rand.New(rand.NewSource(5))
	pairs := make([][2][]uint16, 0, 20000)
	for i := 0; i < 20000; i++ {
		a, b := setUtilRandPair(r)
		pairs = append(pairs, [2][]uint16{a, b})
	}
	hasSVE2 = false
	want := make([]int, len(pairs))
	for i, p := range pairs {
		want[i] = intersection2by2Cardinality(p[0], p[1])
	}
	hasSVE2 = true
	for i, p := range pairs {
		if got := intersection2by2Cardinality(p[0], p[1]); got != want[i] {
			t.Errorf("case %d (sizes %d,%d): cardinality %d with SVE2, %d with Go",
				i, len(p[0]), len(p[1]), got, want[i])
		}
	}
}

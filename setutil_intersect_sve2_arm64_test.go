//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"slices"
	"testing"
)

// Tests for the SVE2 MATCH kernel behind intersection2by2. They run at every
// tier the machine has (see withSetUtilTiers) and compare against a lookup-table
// reference that shares no code with either implementation, so the kernel and the
// Go merge it replaces have to agree everywhere.

func TestSetUtilSVE2Intersect(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilIntersectPairs()...)
	buf := make([]uint16, 2*arrayDefaultMaxSize)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilIntersectRef(p[0], p[1])
			n := intersection2by2(p[0], p[1], buf)
			if !slices.Equal(buf[:n], want) {
				t.Errorf("case %d: sizes %d,%d: intersection2by2 gave %v, want %v", i, len(p[0]), len(p[1]), buf[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2IntersectKernel drives the kernel rather than the dispatcher, so
// the hand-off is covered too: the elements it wrote have to be the first ones of
// the answer, and the indices it reports have to be ones the caller can finish
// the merge from. The tier gate is checked as well: with hasSVE2 off, and for any
// set shorter than a block, the kernel must stay out.
func TestSetUtilSVE2IntersectKernel(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilIntersectPairs()...)
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()
	buf := make([]uint16, 2*arrayDefaultMaxSize)

	hasSVE2 = false
	for _, p := range pairs {
		if pos, i, j := sve2Intersect(p[0], p[1], buf); i >= 0 || j >= 0 || pos != 0 {
			t.Fatalf("kernel engaged with hasSVE2 off (sizes %d,%d): %d,%d,%d", len(p[0]), len(p[1]), pos, i, j)
		}
	}
	if !saved {
		t.Skip("machine has no SVE2")
	}
	hasSVE2 = true
	for k, p := range pairs {
		if len(p[0]) < sve2IntersectBlock || len(p[1]) < sve2IntersectBlock {
			// The kernel checks the block length itself and declines with
			// negative indices, which sends the caller to the Go merge for the
			// whole pair.
			if pos, i, j := sve2Intersect(p[0], p[1], buf); i >= 0 || j >= 0 || pos != 0 {
				t.Errorf("case %d: kernel took sets shorter than a block (%d,%d,%d)", k, pos, i, j)
			}
			continue
		}
		want := setUtilIntersectRef(p[0], p[1])
		pos, i, j := sve2Intersect(p[0], p[1], buf)
		if i < 0 || j < 0 {
			// The kernel may also decline a usable pair: when it decided no block
			// at all it hands the whole pair to the merge rather than a tail it
			// has already walked (covered by TestSetUtilSVE2Intersect).
			if pos != 0 {
				t.Errorf("case %d: refused kernel reported %d elements written", k, pos)
			}
			continue
		}
		// The two bounds that make the kernel safe to call the way the containers
		// call it: the indices are inside the sets, and what it wrote fits the
		// room andArray promises (the smaller of the two sets) while staying
		// within the block it has in registers, which is what lets iandArray pass
		// set1 as its own buffer.
		room := len(p[0])
		if len(p[1]) < room {
			room = len(p[1])
		}
		if i > len(p[0]) || j > len(p[1]) || pos > room || pos > i+sve2IntersectBlock {
			t.Fatalf("case %d: kernel stopped outside the sets or past its room (for %d): %d,%d,%d", k, room, pos, i, j)
		}
		// What it wrote is the front of the answer...
		if !slices.Equal(buf[:pos], want[:pos]) {
			t.Errorf("case %d: kernel wrote %v, want %v", k, buf[:pos], want[:pos])
		}
		// ...and from where it stopped the merge has to supply the rest. A j the
		// caller cannot finish from — too far into set2, dropping an element that
		// still had a match ahead of it — shows up here.
		tail := make([]uint16, 2*arrayDefaultMaxSize)
		n := localintersect2by2(p[0][i:], p[1][j:], tail)
		if got := append(slices.Clone(buf[:pos]), tail[:n]...); !slices.Equal(got, want) {
			t.Errorf("case %d: kernel wrote %d elements up to (%d,%d), then %d more from the merge; want %v, got %v",
				k, pos, i, j, n, want, got)
		}
	}
}

// TestSetUtilSVE2IntersectInPlace covers the way iandArray uses the operation:
// the buffer is the first set itself, so the kernel has to keep its writes behind
// its read cursor.
func TestSetUtilSVE2IntersectInPlace(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilIntersectPairs()...)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilIntersectRef(p[0], p[1])
			set1 := slices.Clone(p[0])
			n := intersection2by2(set1, p[1], set1)
			if !slices.Equal(set1[:n], want) {
				t.Errorf("case %d: sizes %d,%d: in-place intersection gave %v, want %v", i, len(p[0]), len(p[1]), set1[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2IntersectThinBuffer covers the way andArray uses the operation:
// the buffer is a fresh container's content, with capacity for as many elements as
// the two sets can have in common at most and length zero. The capacity, not the
// length, is the room the kernel may write, and it is the smaller of the two sets
// rather than the first one: a block store that ignored it would run past the end.
func TestSetUtilSVE2IntersectThinBuffer(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilIntersectPairs()...)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilIntersectRef(p[0], p[1])
			room := len(p[0])
			if len(p[1]) < room {
				room = len(p[1])
			}
			buf := make([]uint16, 0, room)
			n := intersection2by2(p[0], p[1], buf)
			if n > room {
				t.Fatalf("case %d: sizes %d,%d: wrote %d elements into room for %d", i, len(p[0]), len(p[1]), n, room)
			}
			if !slices.Equal(buf[:n], want) {
				t.Errorf("case %d: sizes %d,%d: intersection into a thin buffer gave %v, want %v", i, len(p[0]), len(p[1]), buf[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2IntersectRandomized is the fuzz-shaped check that runs as an
// ordinary test, so it also runs on the arm64 machine that executes the kernel:
// random sizes, random overlap, both tiers, against the reference. The thin buffer
// the containers really pass is the one it writes into.
func TestSetUtilSVE2IntersectRandomized(t *testing.T) {
	iters := 20000
	if testing.Short() {
		iters = 1000
	}
	withSetUtilTiers(t, func(t *testing.T) {
		r := rand.New(rand.NewSource(20261212))
		for it := 0; it < iters; it++ {
			var a, b []uint16
			if it%3 == 0 {
				a, b = setUtilIntersectPair(r)
			} else {
				a, b = setUtilRandPair(r)
			}
			want := setUtilIntersectRef(a, b)
			room := len(a)
			if len(b) < room {
				room = len(b)
			}
			buf := make([]uint16, 0, room)
			n := intersection2by2(a, b, buf)
			if !slices.Equal(buf[:n], want) {
				t.Fatalf("sizes %d,%d: intersection2by2 gave %v, want %v", len(a), len(b), buf[:n], want)
			}
		}
	})
}

// setUtilIntersectPairs builds the pairs that make the hand-off from the block
// walk to the merge the interesting part: set2 runs out, or stops partway, while
// there is still a whole block of set1 to be decided, so the indices the kernel
// hands back are the only thing keeping a matched element from going unwritten.
func setUtilIntersectPairs() (pairs [][2][]uint16) {
	run := func(from uint16, n int) []uint16 {
		out := make([]uint16, 0, n)
		for v := from; len(out) < n; v++ {
			out = append(out, v)
			if v == 0xFFFF {
				break
			}
		}
		return out
	}
	add := func(a, b []uint16) { pairs = append(pairs, [2][]uint16{a, b}) }

	for _, n := range []int{8, 9, 15, 16, 17, 64, 65, 512, 1024, 4096} {
		set1 := run(1000, n)
		// set2 ends exactly at, just below and just above a block boundary of
		// set1, holding elements of that block either way.
		for _, m := range []int{0, 1, 7, 8, 9, n / 2, n - 1, n} {
			if m > n {
				continue
			}
			add(set1, set1[:m])
			// shifted by one, so equal values sit in different blocks
			if m > 0 && m < n {
				add(set1, set1[1:m+1])
			}
		}
		// set2 is a strided subset: its blocks match only some lanes
		strided := make([]uint16, 0, n/3+1)
		for i := 0; i < n; i += 3 {
			strided = append(strided, set1[i])
		}
		add(set1, strided)
		// set2 holds the lower part of the range only, and then sits entirely
		// below set1, and entirely above it
		add(set1, run(1000, n/4))
		add(set1, run(500, n/4))
		add(set1, run(uint16(1000+n), n/4))
		// every block of set1 matched, in a shape where the walk does retire
		// blocks: set2 is shifted by one value so maxima never tie
		shifted := make([]uint16, 0, n)
		for i := 0; i < n; i++ {
			shifted = append(shifted, set1[i]+1)
		}
		add(set1, shifted)
		// set2 is much smaller than set1 but not lopsided enough for the
		// galloping path, so the balanced kernel still runs
		if n >= 64 {
			add(set1, set1[:n/16])
		}
		// A pair the walk has to give up on after it has written something: set2
		// matches set1's first four blocks and then nothing until well past the
		// sixteen steps the walk may spend without a store, so what is left of the
		// answer has to come from the merge, starting at the cursors the give-up
		// reports. Handing the tail over at that moment is a path of its own.
		if n >= 128 {
			gap := make([]uint16, 0, 32+n/2)
			gap = append(gap, set1[:32]...)
			gap = append(gap, set1[n/2:]...)
			add(set1, gap)
			// The same shape with nothing written first, where the kernel has to
			// refuse and the merge has to write the whole answer.
			add(set1, set1[n/2:])
		}
	}
	// Nothing in common, at a size where one block is decided and the rest is
	// left to the merge: nothing is written, and the walk still has to run.
	stride := func(from uint16, step uint16) []uint16 {
		out := make([]uint16, 0, 9)
		for v := from; len(out) < 9; v += step {
			out = append(out, v)
		}
		return out
	}
	add(stride(0, 2), stride(1, 2))
	// Identical sets at a size where the walk retires nothing: the kernel has to
	// decline and the merge has to write the whole answer.
	add(run(0, 64), run(0, 64))
	return pairs
}

// setUtilIntersectPair is the randomized shape the intersection kernel is
// sensitive to: the second set stops covering new values partway through the
// first, so the walk reaches the end of set2 while a block of set1 is still live.
func setUtilIntersectPair(r *rand.Rand) (s1, s2 []uint16) {
	steps := r.Intn(1 + r.Intn(4200))
	cut := r.Intn(steps + 1)
	for i, v := 0, 0; i < steps; i++ {
		v += r.Intn(20) + 1
		if v > 65535 {
			break
		}
		if r.Intn(2) == 0 {
			s1 = append(s1, uint16(v))
		}
		if i < cut && r.Intn(3) != 0 {
			s2 = append(s2, uint16(v))
		}
	}
	return s1, s2
}

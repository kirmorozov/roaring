//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"slices"
	"testing"
)

// Tests for the SVE2 MATCH kernel behind difference. They run at every tier the
// machine has (see withSetUtilTiers) and compare against a lookup-table
// reference that shares no code with either implementation, so the kernel and
// the Go merge it replaces have to agree everywhere.

func TestSetUtilSVE2Difference(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilDiffPairs()...)
	buf := make([]uint16, 2*arrayDefaultMaxSize)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilDifferenceRef(p[0], p[1])
			n := difference(p[0], p[1], buf)
			if !slices.Equal(buf[:n], want) {
				t.Errorf("case %d: sizes %d,%d: difference gave %v, want %v", i, len(p[0]), len(p[1]), buf[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2DifferenceKernel drives the kernel rather than the dispatcher,
// so the hand-off is covered too: the elements it wrote have to be the first
// ones of the answer, and the indices it reports have to be ones the caller can
// finish the merge from. The tier gate is checked as well: with hasSVE2 off, and
// for any set shorter than a block, the kernel must stay out.
func TestSetUtilSVE2DifferenceKernel(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilDiffPairs()...)
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()
	buf := make([]uint16, 2*arrayDefaultMaxSize)

	hasSVE2 = false
	for _, p := range pairs {
		if pos, i, j := sve2Difference(p[0], p[1], buf); i >= 0 || j >= 0 || pos != 0 {
			t.Fatalf("kernel engaged with hasSVE2 off (sizes %d,%d): %d,%d,%d", len(p[0]), len(p[1]), pos, i, j)
		}
	}
	if !saved {
		t.Skip("machine has no SVE2")
	}
	hasSVE2 = true
	for k, p := range pairs {
		if len(p[0]) < sve2DiffBlock || len(p[1]) < sve2DiffBlock {
			// The kernel checks the block length itself and declines with
			// negative indices, which sends the caller to the Go merge for
			// the whole pair.
			if pos, i, j := sve2Difference(p[0], p[1], buf); i >= 0 || j >= 0 || pos != 0 {
				t.Errorf("case %d: kernel took sets shorter than a block (%d,%d,%d)", k, pos, i, j)
			}
			continue
		}
		want := setUtilDifferenceRef(p[0], p[1])
		pos, i, j := sve2Difference(p[0], p[1], buf)
		if i < 0 || j < 0 {
			// The kernel may also decline a usable pair: when it stores no
			// element at all it has decided nothing, and handing that to the
			// merge would repeat its work, so it refuses and the caller merges
			// the whole pair (covered by TestSetUtilSVE2Difference).
			if pos != 0 {
				t.Errorf("case %d: refused kernel reported %d elements written", k, pos)
			}
			continue
		}
		if i > len(p[0]) || j > len(p[1]) || pos > i {
			t.Fatalf("case %d: kernel stopped outside the sets or ahead of its read cursor: %d,%d,%d", k, pos, i, j)
		}
		// What it wrote is the front of the answer...
		if !slices.Equal(buf[:pos], want[:pos]) {
			t.Errorf("case %d: kernel wrote %v, want %v", k, buf[:pos], want[:pos])
		}
		// ...and from where it stopped the merge has to supply the rest. A j
		// the caller cannot finish from — too far into set2, dropping an
		// element that still had a match ahead of it — shows up here.
		tail := make([]uint16, 2*arrayDefaultMaxSize)
		n := difference(p[0][i:], p[1][j:], tail)
		if got := append(slices.Clone(buf[:pos]), tail[:n]...); !slices.Equal(got, want) {
			t.Errorf("case %d: kernel wrote %d elements up to (%d,%d), then %d more from the merge; want %v, got %v",
				k, pos, i, j, n, want, got)
		}
	}
}

// TestSetUtilSVE2DifferenceInPlace covers the way iandNotArray uses the
// operation: the buffer is the first set itself, so the kernel has to keep its
// writes behind its read cursor.
func TestSetUtilSVE2DifferenceInPlace(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilDiffPairs()...)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilDifferenceRef(p[0], p[1])
			set1 := slices.Clone(p[0])
			n := difference(set1, p[1], set1)
			if !slices.Equal(set1[:n], want) {
				t.Errorf("case %d: sizes %d,%d: in-place difference gave %v, want %v", i, len(p[0]), len(p[1]), set1[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2DifferenceRandomized is the fuzz-shaped check that runs as an
// ordinary test, so it also runs on the arm64 machine that executes the kernel:
// random sizes, random overlap, both tiers, against the reference.
func TestSetUtilSVE2DifferenceRandomized(t *testing.T) {
	iters := 20000
	if testing.Short() {
		iters = 1000
	}
	buf := make([]uint16, 2*arrayDefaultMaxSize)
	withSetUtilTiers(t, func(t *testing.T) {
		r := rand.New(rand.NewSource(20261212))
		for it := 0; it < iters; it++ {
			var a, b []uint16
			if it%3 == 0 {
				a, b = setUtilDiffPair(r)
			} else {
				a, b = setUtilRandPair(r)
			}
			want := setUtilDifferenceRef(a, b)
			n := difference(a, b, buf)
			if !slices.Equal(buf[:n], want) {
				t.Fatalf("sizes %d,%d: difference gave %v, want %v", len(a), len(b), buf[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2DifferenceThinBuffer covers the way andNotArray uses the
// operation: the buffer is a fresh container's content, which has capacity for
// all of set1 but length zero, so everything has to be written from the capacity
// rather than from the length of the slice handed over.
func TestSetUtilSVE2DifferenceThinBuffer(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilDiffPairs()...)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilDifferenceRef(p[0], p[1])
			buf := make([]uint16, 0, len(p[0]))
			n := difference(p[0], p[1], buf)
			if !slices.Equal(buf[:n], want) {
				t.Errorf("case %d: sizes %d,%d: difference into a thin buffer gave %v, want %v", i, len(p[0]), len(p[1]), buf[:n], want)
			}
		}
	})
}

// setUtilDiffPairs builds the pairs that make the hand-off from the block walk
// to the merge the interesting part: set2 runs out, or stops partway, while
// there is still a whole block of set1 to be decided, so the indices the kernel
// hands back are the only thing keeping a matched element from being written.
func setUtilDiffPairs() (pairs [][2][]uint16) {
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
		// set2 holds the lower part of the range only
		add(set1, run(1000, n/4))
		// set2 sits entirely below set1, and entirely above it
		add(set1, run(500, n/4))
		add(set1, run(uint16(1000+n), n/4))
	}
	// Nothing in common, at a size where one block is decided and the rest is
	// left to the merge: everything has to be written, nothing is skipped.
	stride := func(from uint16, step uint16) []uint16 {
		out := make([]uint16, 0, 9)
		for v := from; len(out) < 9; v += step {
			out = append(out, v)
		}
		return out
	}
	add(stride(0, 2), stride(1, 2))
	return pairs
}

// TestSetUtilSVE2DifferenceWorthTrying pins the gate in front of the kernel. It
// is deliberately one block, where the symmetric-difference gate asks for four:
// the eight-against-eight rows are the ones the kernel wins, so a gate that
// refused them would throw the win away. The two refusals below are what keep a
// pair too small for a block from paying for a call it cannot use.
func TestSetUtilSVE2DifferenceWorthTrying(t *testing.T) {
	if sve2DiffBlock != 8 {
		t.Fatalf("a block is %d elements, want 8", sve2DiffBlock)
	}
	full := make([]uint16, sve2DiffBlock)
	for i := range full {
		full[i] = uint16(i)
	}
	short := full[:sve2DiffBlock-1]
	if !sve2DifferenceWorthTrying(full, full) {
		t.Errorf("gate refused two sets of a whole block")
	}
	if sve2DifferenceWorthTrying(short, full) || sve2DifferenceWorthTrying(full, short) {
		t.Errorf("gate accepted a set of %d, short of a block", len(short))
	}
	// The empty cases the caller already answers on its own must be refused too,
	// so that the hook never sees a pair whose answer is known beforehand.
	if sve2DifferenceWorthTrying(nil, full) || sve2DifferenceWorthTrying(full, nil) {
		t.Errorf("gate accepted an empty set")
	}
}

// setUtilDiffPair is the randomized shape the difference kernel is sensitive to:
// the second set stops covering new values partway through the first, so the
// walk reaches the end of set2 while a block of set1 is still live.
func setUtilDiffPair(r *rand.Rand) (s1, s2 []uint16) {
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

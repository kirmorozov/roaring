//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"slices"
	"testing"
)

// Tests for the SVE2 MATCH kernel behind exclusiveUnion2by2. They run at every
// tier the machine has (see withSetUtilTiers) and compare against a reference
// that counts through lookup tables and shares no code with either
// implementation, so the kernel and the Go merge it replaces have to agree
// everywhere.

func TestSetUtilSVE2ExclusiveUnion(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilXorPairs()...)
	buf := make([]uint16, 0, 2*arrayDefaultMaxSize)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilExclusiveUnionRef(p[0], p[1])
			n := exclusiveUnion2by2(p[0], p[1], buf)
			if !slices.Equal(buf[:n], want) {
				t.Errorf("case %d: sizes %d,%d: exclusiveUnion2by2 gave %v, want %v", i, len(p[0]), len(p[1]), buf[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2ExclusiveUnionKernel drives the kernel rather than the
// dispatcher, so the hand-off is covered too: the blocks it wrote have to be the
// front of the answer in sorted order, and the indices it reports have to be ones
// the caller can finish the merge from. The tier gate is checked as well: with
// hasSVE2 off, and for any set shorter than a block, the kernel must stay out.
func TestSetUtilSVE2ExclusiveUnionKernel(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilXorPairs()...)
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()
	buf := make([]uint16, 0, 2*arrayDefaultMaxSize)

	hasSVE2 = false
	for _, p := range pairs {
		if pos, i, j := sve2ExclusiveUnion(p[0], p[1], buf); i >= 0 || j >= 0 || pos != 0 {
			t.Fatalf("kernel engaged with hasSVE2 off (sizes %d,%d): %d,%d,%d", len(p[0]), len(p[1]), pos, i, j)
		}
	}
	if !saved {
		t.Skip("machine has no SVE2")
	}
	hasSVE2 = true
	// The dispatcher finishes a run-out side by copying what the other side has
	// left (see exclusiveUnion2by2). That is only covered if some pair here lets
	// the kernel consume a set entirely, so the count is checked, not assumed.
	exhausted := 0
	for k, p := range pairs {
		if len(p[0]) < sve2XorBlock || len(p[1]) < sve2XorBlock {
			// The kernel checks the block length itself and declines with
			// negative indices, which sends the caller to the Go merge for the
			// whole pair.
			if pos, i, j := sve2ExclusiveUnion(p[0], p[1], buf); i >= 0 || j >= 0 || pos != 0 {
				t.Errorf("case %d: kernel took sets shorter than a block (%d,%d,%d)", k, pos, i, j)
			}
			continue
		}
		want := setUtilExclusiveUnionRef(p[0], p[1])
		pos, i, j := sve2ExclusiveUnion(p[0], p[1], buf)
		if i < 0 || j < 0 {
			// The kernel may also decline a usable pair: when it decided no block
			// at all it hands the whole pair to the merge rather than a tail it
			// has already walked (covered by TestSetUtilSVE2ExclusiveUnion).
			if pos != 0 {
				t.Errorf("case %d: refused kernel reported %d elements written", k, pos)
			}
			continue
		}
		// The two bounds that make the kernel safe to call the way xorArray calls
		// it: the indices are inside the sets, and what it wrote is no more than
		// the elements it consumed — the room xorArray gives it is |set1|+|set2|,
		// and consumed elements are what that room is measured in.
		if i > len(p[0]) || j > len(p[1]) || pos > i+j {
			t.Fatalf("case %d: kernel stopped outside the sets or past the room its own walk consumed: %d,%d,%d", k, pos, i, j)
		}
		// What it wrote is the front of the answer, and it is in order: a block
		// written out of its place in the sorted order shows up here, which is the
		// failure mode a two-set walk has and a one-set walk does not.
		if !slices.IsSorted(buf[:pos]) {
			t.Errorf("case %d: kernel wrote unsorted output %v", k, buf[:pos])
		}
		if !slices.Equal(buf[:pos], want[:pos]) {
			t.Errorf("case %d: kernel wrote %v, want %v", k, buf[:pos], want[:pos])
		}
		if i == len(p[0]) || j == len(p[1]) {
			exhausted++
		}
		// ...and from where it stopped the merge has to supply the rest, the way
		// exclusiveUnion2by2 does it: with the kernel off, so that it is the
		// portable merge being asked to finish and not the kernel again. A cursor
		// that skips an element — an advance past a value still owed to the answer
		// — shows up here as a missing element.
		tail := make([]uint16, 0, 2*arrayDefaultMaxSize)
		saved := hasSVE2
		hasSVE2 = false
		n := exclusiveUnion2by2(p[0][i:], p[1][j:], tail)
		hasSVE2 = saved
		if got := append(slices.Clone(buf[:pos]), tail[:n]...); !slices.Equal(got, want) {
			t.Errorf("case %d: kernel wrote %d elements up to (%d,%d), then %d more from the merge; want %v, got %v",
				k, pos, i, j, n, want, got)
		}
	}
	// The dispatcher answers a run-out side by copying what the other side has
	// left, which is only reached when the kernel consumes a set; if no pair here
	// did that, that path would be untested and this test would still pass.
	if exhausted == 0 {
		t.Fatal("no pair let the kernel run either set out, so the caller's copy path went untested")
	}
}

// TestSetUtilSVE2ExclusiveUnionWorthTrying pins the size gate on its own, since
// it is a tuning rule and not a matter of correctness: a pair the walk cannot
// afford must not be attempted at all, and the boundary is four blocks a side.
func TestSetUtilSVE2ExclusiveUnionWorthTrying(t *testing.T) {
	if sve2XorMinSet != 4*sve2XorBlock {
		t.Fatalf("gate is %d elements, want four blocks of %d", sve2XorMinSet, sve2XorBlock)
	}
	full := make([]uint16, sve2XorMinSet)
	for i := range full {
		full[i] = uint16(i)
	}
	short := full[:sve2XorMinSet-1]
	if !sve2XorWorthTrying(full, full) {
		t.Errorf("gate refused two sets of %d", sve2XorMinSet)
	}
	if sve2XorWorthTrying(short, full) || sve2XorWorthTrying(full, short) {
		t.Errorf("gate accepted a set of %d, below the four-block floor", len(short))
	}
}

// TestSetUtilSVE2ExclusiveUnionThinBuffer covers the way xorArray uses the
// operation: the buffer is a fresh container's content, with capacity for the
// elements of both sets and length zero. The capacity, not the length, is the
// room the kernel may write, and the answer can be as long as both sets together
// when they share nothing: a block store that ran ahead of its consumed elements
// would write past the end here rather than merely lose a value.
func TestSetUtilSVE2ExclusiveUnionThinBuffer(t *testing.T) {
	pairs := append(setUtilTestPairs(), setUtilXorPairs()...)
	withSetUtilTiers(t, func(t *testing.T) {
		for i, p := range pairs {
			want := setUtilExclusiveUnionRef(p[0], p[1])
			buf := make([]uint16, 0, len(p[0])+len(p[1]))
			n := exclusiveUnion2by2(p[0], p[1], buf)
			if n > cap(buf) {
				t.Fatalf("case %d: sizes %d,%d: wrote %d elements into room for %d", i, len(p[0]), len(p[1]), n, cap(buf))
			}
			if !slices.Equal(buf[:n], want) {
				t.Errorf("case %d: sizes %d,%d: exclusive union into a thin buffer gave %v, want %v", i, len(p[0]), len(p[1]), buf[:n], want)
			}
		}
	})
}

// TestSetUtilSVE2ExclusiveUnionRandomized is the fuzz-shaped check that runs as
// an ordinary test, so it also runs on the arm64 machine that executes the
// kernel: random sizes, random overlap, both tiers, against the reference. The
// thin buffer the containers really pass is the one it writes into.
func TestSetUtilSVE2ExclusiveUnionRandomized(t *testing.T) {
	iters := 20000
	if testing.Short() {
		iters = 1000
	}
	withSetUtilTiers(t, func(t *testing.T) {
		r := rand.New(rand.NewSource(20261213))
		for it := 0; it < iters; it++ {
			var a, b []uint16
			if it%3 == 0 {
				a, b = setUtilXorPair(r)
			} else {
				a, b = setUtilRandPair(r)
			}
			want := setUtilExclusiveUnionRef(a, b)
			buf := make([]uint16, 0, len(a)+len(b))
			n := exclusiveUnion2by2(a, b, buf)
			if !slices.Equal(buf[:n], want) {
				t.Fatalf("sizes %d,%d: exclusiveUnion2by2 gave %v, want %v", len(a), len(b), buf[:n], want)
			}
		}
	})
}

// setUtilXorPairs builds the pairs that decide this kernel's two cases: blocks
// whose ranges sit wholly apart, where a whole block goes to the answer, and
// blocks that hold the same eight values, where nothing does. Both have to be
// reached, and so does the shape that reaches neither — two blocks that
// interleave, where the walk has to stop rather than guess.
func setUtilXorPairs() (pairs [][2][]uint16) {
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
		// Identical: every block retires with nothing written, the shape where
		// the walk does all the work and the answer is empty.
		add(set1, slices.Clone(set1))
		// Disjoint and well apart, in both directions: whole blocks only.
		add(set1, run(uint16(1000+n+1), n))
		add(set1, run(500, n))
		// One block of set1 sits wholly below set2's first block, the rest
		// interleaves: some blocks are written, the walk stops partway.
		if n >= 16 {
			low := run(100, 8)
			rest := run(uint16(1000+8), n-8)
			low = append(low, rest...)
			add(set1, low)
		}
		// Shares its first k values and then diverges, so matched blocks and
		// written blocks alternate: k around a block boundary each way.
		for _, k := range []int{0, 1, 7, 8, 9, n / 2, n - 1} {
			if k > n {
				continue
			}
			mixed := slices.Clone(set1[:k])
			// The divergent part starts above everything already in the set, so
			// the pair stays sorted however large k is.
			from := uint16(2000)
			if k > 0 && set1[k-1] >= 1500 {
				from = set1[k-1] + 500
			}
			for v := from; len(mixed) < n; v++ {
				mixed = append(mixed, v)
			}
			add(set1, mixed)
		}
		// Strided: set2 holds every third value of set1, so no two blocks ever
		// hold the same eight values and none is wholly below the other.
		strided := make([]uint16, 0, n/3+1)
		for i := 0; i < n; i += 3 {
			strided = append(strided, set1[i])
		}
		add(set1, strided)
		// Shifted by one: blocks share seven values, so the matched count is
		// never eight and never zero at the same time.
		shifted := make([]uint16, 0, n)
		for i := 0; i < n; i++ {
			shifted = append(shifted, set1[i]+1)
		}
		add(set1, shifted)
		// set2 is much smaller than set1 but not lopsided enough for the
		// galloping path, so the balanced kernel still runs.
		if n >= 64 {
			add(set1, set1[:n/16])
		}
	}
	// Nothing in common, one block each, and equal-length sets one apart: both
	// are shapes where the walk decides a block on its first step.
	stride := func(from uint16, step uint16) []uint16 {
		out := make([]uint16, 0, 9)
		for v := from; len(out) < 9; v += step {
			out = append(out, v)
		}
		return out
	}
	add(stride(0, 2), stride(1, 2))
	add(run(0, 8), run(8, 8))
	add(run(0, 8), run(4, 8))
	return pairs
}

// setUtilXorPair is the randomized shape the xor kernel is sensitive to: one set
// covers a run of values the other does not — so blocks get written — and then
// the two start sharing values again, so the walk has to stop mid-pair and hand
// the rest to the merge.
func setUtilXorPair(r *rand.Rand) (s1, s2 []uint16) {
	steps := r.Intn(1 + r.Intn(4200))
	for i, v := 0, 0; i < steps; i++ {
		v += r.Intn(20) + 1
		if v > 65535 {
			break
		}
		switch r.Intn(4) {
		case 0, 1:
			s1 = append(s1, uint16(v))
		case 2:
			s2 = append(s2, uint16(v))
		default:
			s1 = append(s1, uint16(v))
			s2 = append(s2, uint16(v))
		}
	}
	return s1, s2
}

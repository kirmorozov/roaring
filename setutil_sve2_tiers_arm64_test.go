//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"testing"
)

// Support for testing the SVE2 kernels of setutil*.s. The kernels are checked
// against the pure-Go reference at every tier the machine can run: hasSVE2 on
// selects the kernel, hasSVE2 off selects the Go merge it has to agree with.
// Only tiers the CPU actually has are run — forcing hasSVE2 on a machine
// without SVE2 would raise SIGILL, and the point of the exercise is that such
// a machine silently keeps the Go path.

// withSetUtilTiers runs f once per tier available on this machine.
func withSetUtilTiers(t *testing.T, f func(t *testing.T)) {
	t.Helper()
	saved := hasSVE2
	defer func() { hasSVE2 = saved }()
	tiers := []struct {
		name string
		sve2 bool
	}{{"go", false}}
	if saved {
		tiers = append(tiers, struct {
			name string
			sve2 bool
		}{"sve2", true})
	}
	for _, tier := range tiers {
		sve2 := tier.sve2
		t.Run(tier.name, func(t *testing.T) {
			hasSVE2 = sve2
			f(t)
		})
	}
}

// setUtilTestPairs builds the input pairs the kernels are checked on: the
// vector block boundaries (8 elements, and the odd tails around them), full
// containers, and the shapes that make the block walk do the most work —
// interleaved sets with nothing in common have to be walked to the end.
func setUtilTestPairs() (pairs [][2][]uint16) {
	r := rand.New(rand.NewSource(42))
	add := func(a, b []uint16) { pairs = append(pairs, [2][]uint16{a, b}) }

	sizes := []int{0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 1023, 1024, 4095, 4096}
	for _, n := range sizes {
		for _, share := range []int{n, 0, n / 2, 1} {
			a, b := setUtilSets(r, n, n, share)
			add(a, b)
		}
		if n >= 8 {
			a, b := setUtilSets(r, n, n/3+1, n/6)
			add(a, b)
			a, b = setUtilSets(r, n/3+1, n, n/6)
			add(a, b)
		}
	}

	// Same slice on both sides: a kernel that reads both operands must not
	// care that they alias.
	shared, _ := setUtilSets(r, 1000, 1000, 1000)
	add(shared, shared)

	// Even against odd: perfectly interleaved, nothing in common, so the walk
	// advances one block at a time all the way to the end.
	evens := make([]uint16, 0, 512)
	odds := make([]uint16, 0, 512)
	for i := 0; i < 1024; i++ {
		if i%2 == 0 {
			evens = append(evens, uint16(i))
		} else {
			odds = append(odds, uint16(i))
		}
	}
	add(evens, odds)
	add(odds, evens)

	// Contiguous runs that overlap by half, and runs that do not touch at all.
	run := func(from, to uint16) []uint16 {
		out := make([]uint16, 0, int(to-from)+1)
		for v := from; v <= to; v++ {
			out = append(out, v)
			if v == 0xFFFF {
				break
			}
		}
		return out
	}
	add(run(0, 2047), run(1024, 3071))
	add(run(0, 2047), run(2048, 4095))
	// Values up at the top of the range, where a kernel that treated the
	// elements as signed would go wrong.
	add(run(0xF000, 0xFFFF), run(0xF800, 0xFFFF))
	add([]uint16{65535}, run(0, 4095))
	// One block against one block, the smallest case the kernels take.
	add([]uint16{0, 1, 2, 3, 4, 5, 6, 7}, []uint16{0, 1, 2, 3, 4, 5, 6, 7})
	add([]uint16{0, 1, 2, 3, 4, 5, 6, 7}, []uint16{8, 9, 10, 11, 12, 13, 14, 15})
	return pairs
}

// setUtilRandPair builds two sorted, duplicate-free sets of random size and
// random overlap by walking the value range once and handing each value to set
// one, set two, both or neither. Cheap enough to run tens of thousands of
// times, which is what makes it usable as an in-test fuzz.
func setUtilRandPair(r *rand.Rand) (s1, s2 []uint16) {
	steps := r.Intn(1 + r.Intn(4200)) // biased to small, but reaches full containers
	switch r.Intn(4) {
	case 0: // independent membership: overlap lands wherever the coins fall
		for i, v := 0, 0; i < steps; i++ {
			v += r.Intn(20) + 1
			if v > 65535 {
				break
			}
			if r.Intn(2) == 0 {
				s1 = append(s1, uint16(v))
			}
			if r.Intn(2) == 0 {
				s2 = append(s2, uint16(v))
			}
		}
	case 1: // identical sets, the case where every block compare matches wholly
		for i, v := 0, 0; i < steps; i++ {
			v += r.Intn(20) + 1
			if v > 65535 {
				break
			}
			if r.Intn(2) == 0 {
				s1 = append(s1, uint16(v))
				s2 = append(s2, uint16(v))
			}
		}
	case 2: // disjoint: the walk has to run to the very end before it can say no
		for i, v := 0, 0; i < steps; i++ {
			v += r.Intn(20) + 1
			if v > 65535 {
				break
			}
			if r.Intn(2) == 0 {
				s1 = append(s1, uint16(v))
			} else {
				s2 = append(s2, uint16(v))
			}
		}
	default: // second set is a random subset of the first
		for i, v := 0, 0; i < steps; i++ {
			v += r.Intn(20) + 1
			if v > 65535 {
				break
			}
			if r.Intn(2) == 0 {
				s1 = append(s1, uint16(v))
				if r.Intn(2) == 0 {
					s2 = append(s2, uint16(v))
				}
			}
		}
	}
	return s1, s2
}

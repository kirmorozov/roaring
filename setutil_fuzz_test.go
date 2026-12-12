package roaring

import (
	"slices"
	"testing"
)

// FuzzSetUtilArrayOps drives the sorted-uint16 set operations of setutil.go
// with arbitrary byte strings, and checks each of them against a reference
// that counts through a lookup table. On the arm64 machine that has SVE2 this
// also drives the MATCH kernels, because the operations under test are the
// ones those kernels are dispatched from; the pure-Go merge and the kernel have
// to answer identically on every input.
func FuzzSetUtilArrayOps(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{0, 0, 0, 0})
	f.Add([]byte{1, 0, 2, 0, 3, 0, 4, 0})
	f.Add([]byte{0xFF, 0xFF, 0xFE, 0xFF, 0x00, 0x00, 0x01, 0x00})
	seed := make([]byte, 0, 2*64)
	for i := 0; i < 64; i++ {
		seed = append(seed, byte(i), byte(i*7))
	}
	f.Add(seed)

	f.Fuzz(func(t *testing.T, data []byte) {
		s1, s2 := setUtilFuzzSets(data)

		if got, want := intersection2by2Cardinality(s1, s2), setUtilCardRef(s1, s2); got != want {
			t.Fatalf("sizes %d,%d: intersection2by2Cardinality = %d, want %d", len(s1), len(s2), got, want)
		}
		if got, want := intersects2by2(s1, s2), setUtilCardRef(s1, s2) > 0; got != want {
			t.Fatalf("sizes %d,%d: intersects2by2 = %v, want %v", len(s1), len(s2), got, want)
		}

		buf := make([]uint16, 2*arrayDefaultMaxSize)
		n := intersection2by2(s1, s2, buf)
		if n != setUtilCardRef(s1, s2) || !slices.Equal(buf[:n], setUtilIntersectRef(s1, s2)) {
			t.Fatalf("sizes %d,%d: intersection2by2 returned %d, content wrong", len(s1), len(s2), n)
		}

		n = difference(s1, s2, buf)
		if !slices.Equal(buf[:n], setUtilDifferenceRef(s1, s2)) {
			t.Fatalf("sizes %d,%d: difference produced %v, want %v", len(s1), len(s2), buf[:n], setUtilDifferenceRef(s1, s2))
		}

		n = union2by2(s1, s2, buf)
		if !slices.Equal(buf[:n], setUtilUnionRef(s1, s2)) {
			t.Fatalf("sizes %d,%d: union2by2 produced %v, want %v", len(s1), len(s2), buf[:n], setUtilUnionRef(s1, s2))
		}

		n = exclusiveUnion2by2(s1, s2, buf)
		if !slices.Equal(buf[:n], setUtilExclusiveUnionRef(s1, s2)) {
			t.Fatalf("sizes %d,%d: exclusiveUnion2by2 produced %v, want %v", len(s1), len(s2), buf[:n], setUtilExclusiveUnionRef(s1, s2))
		}
	})
}

// setUtilCardRef counts the values the two sets share through a lookup table.
// It shares no code with either implementation under test, so it can be the
// arbiter between the kernel and the Go merge.
func setUtilCardRef(a, b []uint16) int {
	in := make(map[uint16]struct{}, len(a))
	for _, v := range a {
		in[v] = struct{}{}
	}
	n := 0
	for _, v := range b {
		if _, ok := in[v]; ok {
			n++
		}
	}
	return n
}

// setUtilFuzzSets turns a byte string into two sorted, duplicate-free sets.
// The values come from the input two bytes at a time; the last byte picks how
// the second set is derived from the first, so the same input can yield a
// subset, a shifted copy, a disjoint partner or two independent sets, which is
// what the block kernels are sensitive to.
func setUtilFuzzSets(data []byte) (s1, s2 []uint16) {
	mode := byte(0)
	if len(data) > 0 {
		mode = data[len(data)-1] % 6
		data = data[:len(data)-1]
	}
	seen := make(map[uint16]struct{}, len(data)/2)
	all := make([]uint16, 0, len(data)/2)
	for i := 0; i+1 < len(data); i += 2 {
		v := uint16(data[i]) | uint16(data[i+1])<<8
		if _, ok := seen[v]; !ok {
			seen[v] = struct{}{}
			all = append(all, v)
		}
	}
	slices.Sort(all)

	s1 = all
	switch mode {
	case 0: // second set is the upper half of the first: full overlap, staggered start
		s2 = all[len(all)/2:]
	case 1: // identical
		s2 = all
	case 2: // same count, every value moved up by one: blocks line up, values rarely do
		s2 = make([]uint16, 0, len(all))
		for _, v := range all {
			if v == 0xFFFF {
				continue
			}
			s2 = append(s2, v+1)
		}
	case 3: // even values against odd values: interleaved, disjoint
		s1 = s1[:0:0]
		for _, v := range all {
			if v%2 == 0 {
				s1 = append(s1, v)
			}
		}
		for _, v := range all {
			if v%2 == 1 {
				s2 = append(s2, v)
			}
		}
	case 4: // every third value: the second set runs out while the first is still mid-block
		for i, v := range all {
			if i%3 == 0 {
				s2 = append(s2, v)
			}
		}
	default: // second set is the lower half: the first keeps going past the second's maximum
		s2 = all[:len(all)/2]
	}
	return s1, s2
}

func setUtilIntersectRef(a, b []uint16) []uint16 {
	in := toSet(a)
	out := make([]uint16, 0, len(b))
	for _, v := range b {
		if _, ok := in[v]; ok {
			out = append(out, v)
		}
	}
	return out
}

func setUtilDifferenceRef(a, b []uint16) []uint16 {
	in := toSet(b)
	out := make([]uint16, 0, len(a))
	for _, v := range a {
		if _, ok := in[v]; !ok {
			out = append(out, v)
		}
	}
	return out
}

func setUtilUnionRef(a, b []uint16) []uint16 {
	out := make([]uint16, 0, len(a)+len(b))
	out = append(out, a...)
	out = append(out, b...)
	slices.Sort(out)
	return slices.Compact(out)
}

func setUtilExclusiveUnionRef(a, b []uint16) []uint16 {
	inA, inB := toSet(a), toSet(b)
	out := make([]uint16, 0, len(a)+len(b))
	for _, v := range a {
		if _, ok := inB[v]; !ok {
			out = append(out, v)
		}
	}
	for _, v := range b {
		if _, ok := inA[v]; !ok {
			out = append(out, v)
		}
	}
	slices.Sort(out)
	return out
}

func toSet(a []uint16) map[uint16]struct{} {
	m := make(map[uint16]struct{}, len(a))
	for _, v := range a {
		m[v] = struct{}{}
	}
	return m
}

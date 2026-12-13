package roaring

import (
	"slices"
	"testing"
)

// Tests for intersection2by2 that do not depend on the architecture: the operation
// has to answer the same way in every buffer shape the containers hand it. The
// kernel itself is covered in setutil_intersect_sve2_arm64_test.go.

// FuzzSetUtilIntersect drives intersection2by2 the way the containers call it, in
// the three buffer shapes they use: a wide scratch slice, a fresh container's
// content — capacity for as much as the two sets can have in common, length zero —
// and the first set itself, which is how iandArray uses it and what the kernel's
// write cursor has to stay behind.
func FuzzSetUtilIntersect(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{1, 0, 2, 0, 3, 0, 4, 0})
	f.Add([]byte{0, 0, 2, 0, 4, 0, 6, 0, 1, 0, 3, 0, 5, 0, 7, 0, 0})
	seed := make([]byte, 0, 2*64+1)
	for i := 0; i < 64; i++ {
		seed = append(seed, byte(i*2), byte(i*7))
	}
	f.Add(seed)

	f.Fuzz(func(t *testing.T, data []byte) {
		s1, s2 := setUtilFuzzSets(data)
		want := setUtilIntersectRef(s1, s2)
		room := len(s1)
		if len(s2) < room {
			room = len(s2)
		}

		buf := make([]uint16, 2*arrayDefaultMaxSize)
		if n := intersection2by2(s1, s2, buf); !slices.Equal(buf[:n], want) {
			t.Fatalf("sizes %d,%d: intersection2by2 produced %v, want %v", len(s1), len(s2), buf[:n], want)
		}

		thin := make([]uint16, 0, room)
		if n := intersection2by2(s1, s2, thin); !slices.Equal(thin[:n], want) {
			t.Fatalf("sizes %d,%d: intersection2by2 into a thin buffer produced %v, want %v", len(s1), len(s2), thin[:n], want)
		}

		inPlace := slices.Clone(s1)
		if n := intersection2by2(inPlace, s2, inPlace); !slices.Equal(inPlace[:n], want) {
			t.Fatalf("sizes %d,%d: in-place intersection2by2 produced %v, want %v", len(s1), len(s2), inPlace[:n], want)
		}
	})
}

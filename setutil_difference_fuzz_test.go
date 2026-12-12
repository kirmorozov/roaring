package roaring

import (
	"slices"
	"testing"
)

// Tests for difference that do not depend on the architecture: the operation has
// to answer the same way in every buffer shape the containers hand it. The
// kernel itself is covered in setutil_difference_sve2_arm64_test.go.

// FuzzSetUtilDifference drives difference the way the containers call it, in the
// three buffer shapes they use: a wide scratch slice, a fresh container's content
// with capacity but no length, and the first set itself, which is how
// iandNotArray uses it and what the kernel's write cursor has to stay behind.
func FuzzSetUtilDifference(f *testing.F) {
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
		want := setUtilDifferenceRef(s1, s2)

		buf := make([]uint16, 2*arrayDefaultMaxSize)
		if n := difference(s1, s2, buf); !slices.Equal(buf[:n], want) {
			t.Fatalf("sizes %d,%d: difference produced %v, want %v", len(s1), len(s2), buf[:n], want)
		}

		thin := make([]uint16, 0, len(s1))
		if n := difference(s1, s2, thin); !slices.Equal(thin[:n], want) {
			t.Fatalf("sizes %d,%d: difference into a thin buffer produced %v, want %v", len(s1), len(s2), thin[:n], want)
		}

		inPlace := slices.Clone(s1)
		if n := difference(inPlace, s2, inPlace); !slices.Equal(inPlace[:n], want) {
			t.Fatalf("sizes %d,%d: in-place difference produced %v, want %v", len(s1), len(s2), inPlace[:n], want)
		}
	})
}

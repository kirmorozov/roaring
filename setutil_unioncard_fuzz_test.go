package roaring

// Fuzz for counting the union of two sorted uint16 sets. The shared
// FuzzSetUtilArrayOps drives the operations that write into a buffer; this one
// drives the counting route, which is the one the SVE2 union-cardinality kernel
// replaces, against a reference that builds the sorted union and shares no code
// with it.
//
// go test -run - -fuzz FuzzSetUtilUnionCardinality

import (
	"testing"
)

func FuzzSetUtilUnionCardinality(f *testing.F) {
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
		// One check, against a reference that builds the sorted union: both the
		// SVE2 route and the portable merge are compared to the same number, so a
		// fuzz run with the tier on and a run with it off cannot disagree.
		if got, want := union2by2Cardinality(s1, s2), len(setUtilUnionRef(s1, s2)); got != want {
			t.Fatalf("sizes %d,%d: union2by2Cardinality = %d, want %d", len(s1), len(s2), got, want)
		}
	})
}

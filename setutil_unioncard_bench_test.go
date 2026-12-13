package roaring

// Benchmarks for the cardinality of the union of two sorted uint16 sets, the
// kernel an array container runs for orCardinality against another array
// container (Bitmap.OrCardinality on two array containers reaches it). They
// mirror the shapes of setUtilCases in setutil_bench_test.go, so a change to
// this kernel is read against the same sizes and overlap densities as the
// other rows.
//
// go test -bench BenchmarkSetUtilUnionCardinality -run -
// go test -bench BenchmarkSetUtilBitmapOrCardinality -run -

import (
	"math/rand"
	"testing"
)

func BenchmarkSetUtilUnionCardinality(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	for _, c := range setUtilCases {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilSets(r, c.n1, c.n2, c.share)
			b.SetBytes(int64(len(s1) + len(s2)))
			n := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				n += union2by2Cardinality(s1, s2)
			}
			setUtilSink += n
		})
	}
}

// BenchmarkSetUtilBitmapOrCardinality is the container-level row: two bitmaps
// whose containers are all arrays, so every container of one meets an array of
// the other and the kernel is the work being measured.
func BenchmarkSetUtilBitmapOrCardinality(b *testing.B) {
	a, bm := setUtilBitmaps(11, 1024, 512)
	card := uint64(0)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		card += a.OrCardinality(bm)
	}
	setUtilSink += int(card)
}

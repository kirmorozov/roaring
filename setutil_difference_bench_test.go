package roaring

import "testing"

// BenchmarkRealDataAndNot runs AndNot over consecutive bitmaps of the shipped
// datasets, the way BenchmarkRealDataAggregate does for the other operations.
// AndNot is what arrayContainer.andNotArray — and with it difference — sits
// behind, so this is the honest check on real bitmaps that the block walk helps
// outside the synthetic shapes of BenchmarkSetUtilDifference.
func BenchmarkRealDataAndNot(b *testing.B) {
	benchmarkRealDataAggregate(b, func(bitmaps []*Bitmap) uint64 {
		tot := uint64(0)
		for i := 1; i < len(bitmaps); i++ {
			tot += AndNot(bitmaps[i-1], bitmaps[i]).GetCardinality()
		}
		return tot
	})
}

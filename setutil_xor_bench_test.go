package roaring

// Benchmarks for the symmetric difference of two sorted uint16 sets, the kernel
// an array container runs when it is xored with another array container. The
// shapes are the setUtilCases the other kernels are measured on, so a change
// here is read against the same sizes and overlap densities, plus the rows this
// operation has and the others do not: two sets whose runs of values alternate
// between them, which is the shape its block walk decides eight values at a
// time, and the container-level and dataset rows that reach it through Xor.
//
// go test -bench BenchmarkSetUtilExclusiveUnion -run -
// go test -bench BenchmarkSetUtilBitmapXor -run -
// BENCH_REAL_DATA=1 go test -bench BenchmarkRealDataXor -run -

import (
	"math/rand"
	"testing"
)

func BenchmarkSetUtilExclusiveUnion(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	for _, c := range setUtilCases {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilSets(r, c.n1, c.n2, c.share)
			// The buffer xorArray hands over: room for both sets, no length.
			buf := make([]uint16, 0, len(s1)+len(s2))
			b.SetBytes(int64(len(s1) + len(s2)))
			n := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				n += exclusiveUnion2by2(s1, s2, buf[:0])
			}
			setUtilSink += n
		})
	}
}

// setUtilRunPair builds two sets of n values each over a shared range, where
// values are handed out in whole blocks of eight to set 1, to set 2, or to both.
// A block only set 1 holds has its maximum below the next block set 2 holds, and
// a block both hold is the same eight values on both sides, so the whole-block
// stores and the matched-block advances the SVE2 walk is built for are what this
// shape exercises; the random sets above, drawn from a range four times as wide
// as the sets, interleave value by value and decide nothing blockwise.
func setUtilRunPair(r *rand.Rand, n int) (s1, s2 []uint16) {
	s1 = make([]uint16, 0, n)
	s2 = make([]uint16, 0, n)
	for v := 0; len(s1) < n || len(s2) < n; v += 8 {
		switch r.Intn(4) {
		case 0: // only set 1
			for k := 0; k < 8 && len(s1) < n; k++ {
				s1 = append(s1, uint16(v+k))
			}
		case 1: // only set 2
			for k := 0; k < 8 && len(s2) < n; k++ {
				s2 = append(s2, uint16(v+k))
			}
		default: // both, the same eight values
			for k := 0; k < 8 && len(s1) < n; k++ {
				s1 = append(s1, uint16(v+k))
				s2 = append(s2, uint16(v+k))
			}
		}
	}
	return s1, s2
}

// BenchmarkSetUtilExclusiveUnionRuns is the row the block walk can win on: half
// the values are shared blockwise and half belong to one set alone, so it
// retires a block on almost every step instead of stopping on the first
// interleaved pair the way it has to on the random shapes.
func BenchmarkSetUtilExclusiveUnionRuns(b *testing.B) {
	r := rand.New(rand.NewSource(9))
	for _, c := range []struct {
		name string
		n    int
	}{
		{"n64", 64}, {"n256", 256}, {"n1024", 1024}, {"n4096", 4096},
	} {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilRunPair(r, c.n)
			buf := make([]uint16, 0, len(s1)+len(s2))
			b.SetBytes(int64(len(s1) + len(s2)))
			count := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				count += exclusiveUnion2by2(s1, s2, buf[:0])
			}
			setUtilSink += count
		})
	}
}

// BenchmarkSetUtilBitmapXor is the container-level row: two bitmaps whose
// containers are all arrays, so every container of one meets an array of the
// other and the kernel is the work being measured. It builds the result the way
// Xor does, which is also what Bitmap.Xor leaves behind.
func BenchmarkSetUtilBitmapXor(b *testing.B) {
	a, bm := setUtilBitmaps(11, 1024, 512)
	card := uint64(0)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		card += Xor(a, bm).GetCardinality()
	}
	setUtilSink += int(card)
}

// BenchmarkRealDataXor is the honest check on the shipped datasets, which are
// made of array containers: a kernel change has to pay off here too, not only
// on the synthetic shapes above.
func BenchmarkRealDataXor(b *testing.B) {
	benchmarkRealDataAggregate(b, func(bitmaps []*Bitmap) uint64 {
		tot := uint64(0)
		for i := 1; i < len(bitmaps); i++ {
			tot += Xor(bitmaps[i-1], bitmaps[i]).GetCardinality()
		}
		return tot
	})
}

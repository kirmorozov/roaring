package roaring

// Benchmarks for the sorted-uint16 kernels of setutil.go, the ones array
// containers run for their set operations. They call the same entry points the
// containers call (intersection2by2Cardinality, intersects2by2, difference,
// intersection2by2) at the sizes those containers reach, across sizes and
// overlap densities, so a kernel change shows up here before it shows up in a
// bitmap-level benchmark, where the same kernel is only a fraction of the work.
//
// go test -bench BenchmarkSetUtil -run -
// go test -bench BenchmarkSetUtilBitmap -run -
// BENCH_REAL_DATA=1 go test -bench BenchmarkRealDataAndCardinality -run -

import (
	"math/rand"
	"slices"
	"testing"
)

// setUtilSink keeps the computed results alive: without it the compiler can
// delete a call whose result nothing reads.
var setUtilSink int

// setUtilCases are the shapes the kernels get asked for. Sizes run from the
// shortest pair the vector kernels accept to two full containers; share is the
// number of values the two sets have in common, which is what decides how much
// of the walk the two sides spend advancing together. The last two rows are
// the extremes (nothing in common, everything in common) and the one before
// them the most lopsided split that still takes the balanced merge: past a
// 64x size ratio the callers pick the galloping path instead.
var setUtilCases = []struct {
	name          string
	n1, n2, share int
}{
	{"n8", 8, 8, 4},
	{"n16", 16, 16, 8},
	{"n64", 64, 64, 32},
	{"n256", 256, 256, 128},
	{"n1024", 1024, 1024, 512},
	{"n4096", 4096, 4096, 2048},
	{"n4096-disjoint", 4096, 4096, 0},
	{"n4096-equal", 4096, 4096, 4096},
	{"n1024-by-32", 1024, 32, 16},
}

// setUtilSets builds two sorted, duplicate-free sets of n1 and n2 values that
// share exactly share of them.
func setUtilSets(r *rand.Rand, n1, n2, share int) (s1, s2 []uint16) {
	if share > n1 {
		share = n1
	}
	if share > n2 {
		share = n2
	}
	total := n1 + n2 - share
	domain := 4 * total
	if domain < 64 {
		domain = 64
	}
	// Distinct values, so that drawing them cannot produce a duplicate.
	perm := r.Perm(domain)
	pool := make([]uint16, total)
	for i := range pool {
		pool[i] = uint16(perm[i])
	}
	// Which values end up shared, and which set the rest belong to, is random;
	// r.Perm handed them out in ascending order.
	r.Shuffle(total, func(i, j int) { pool[i], pool[j] = pool[j], pool[i] })
	s1 = append(append(make([]uint16, 0, n1), pool[:share]...), pool[share:n1]...)
	s2 = append(append(make([]uint16, 0, n2), pool[:share]...), pool[n1:total]...)
	slices.Sort(s1)
	slices.Sort(s2)
	return s1, s2
}

func BenchmarkSetUtilIntersectCardinality(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	for _, c := range setUtilCases {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilSets(r, c.n1, c.n2, c.share)
			b.SetBytes(int64(len(s1) + len(s2)))
			n := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				n += intersection2by2Cardinality(s1, s2)
			}
			setUtilSink += n
		})
	}
}

func BenchmarkSetUtilIntersects(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	for _, c := range setUtilCases {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilSets(r, c.n1, c.n2, c.share)
			// Two sets with nothing in common make the walk run to the end,
			// which is the case a "does anything match" kernel has to be good
			// at; the others stop at the first pair.
			b.SetBytes(int64(len(s1) + len(s2)))
			n := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if intersects2by2(s1, s2) {
					n++
				}
			}
			setUtilSink += n
		})
	}
}

func BenchmarkSetUtilDifference(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	buffer := make([]uint16, 2*arrayDefaultMaxSize)
	for _, c := range setUtilCases {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilSets(r, c.n1, c.n2, c.share)
			b.SetBytes(int64(len(s1) + len(s2)))
			n := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				n += difference(s1, s2, buffer)
			}
			setUtilSink += n
		})
	}
}

func BenchmarkSetUtilIntersection(b *testing.B) {
	r := rand.New(rand.NewSource(7))
	buffer := make([]uint16, arrayDefaultMaxSize)
	for _, c := range setUtilCases {
		b.Run(c.name, func(b *testing.B) {
			s1, s2 := setUtilSets(r, c.n1, c.n2, c.share)
			b.SetBytes(int64(len(s1) + len(s2)))
			n := 0
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				n += intersection2by2(s1, s2, buffer)
			}
			setUtilSink += n
		})
	}
}

// setUtilBitmaps builds two bitmaps whose containers are all array containers
// (each of the 256 high-16-bit buckets stays under the 4096-element limit),
// with the same keys on both sides so every container is paired with one of
// the other bitmap. share is the number of values per container the two sides
// have in common.
func setUtilBitmaps(seed int64, perContainer, share int) (a, bm *Bitmap) {
	r := rand.New(rand.NewSource(seed))
	a, bm = NewBitmap(), NewBitmap()
	for key := 0; key < 256; key++ {
		base := uint32(key) << 16
		pool := r.Perm(65536)
		for i := 0; i < perContainer; i++ {
			v := base + uint32(pool[i])
			a.Add(v)
			if i < share {
				bm.Add(v)
			}
		}
		// The values the second bitmap gets on its own, drawn from the rest of
		// the same bucket.
		for i := perContainer; i < perContainer+(perContainer-share); i++ {
			bm.Add(base + uint32(pool[i]))
		}
	}
	return a, bm
}

func BenchmarkSetUtilBitmapAndCardinality(b *testing.B) {
	a, bm := setUtilBitmaps(11, 1024, 512)
	card := uint64(0)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		card += a.AndCardinality(bm)
	}
	setUtilSink += int(card)
}

func BenchmarkSetUtilBitmapAnd(b *testing.B) {
	a, bm := setUtilBitmaps(11, 1024, 512)
	card := uint64(0)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		card += And(a, bm).GetCardinality()
	}
	setUtilSink += int(card)
}

func BenchmarkSetUtilBitmapIntersects(b *testing.B) {
	// No value in common, so every pair of containers is asked and every answer
	// is no: the walk a kernel has to do before it can say "no intersection"
	// is what this measures.
	a, bm := setUtilBitmaps(13, 1024, 0)
	n := 0
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if a.Intersects(bm) {
			n++
		}
	}
	setUtilSink += n
}

func BenchmarkSetUtilBitmapAndNot(b *testing.B) {
	a, bm := setUtilBitmaps(11, 1024, 512)
	card := uint64(0)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		card += AndNot(a, bm).GetCardinality()
	}
	setUtilSink += int(card)
}

// BenchmarkRealDataAndCardinality and BenchmarkRealDataIntersects mirror
// BenchmarkRealDataAndInPlace on the shipped datasets: array containers are
// what those datasets are made of, so they are the honest check that a kernel
// change helps on real bitmaps and not only on the synthetic shapes above.
func BenchmarkRealDataAndCardinality(b *testing.B) {
	benchmarkRealDataAggregate(b, func(bitmaps []*Bitmap) uint64 {
		tot := uint64(0)
		for i := 1; i < len(bitmaps); i++ {
			tot += bitmaps[i-1].AndCardinality(bitmaps[i])
		}
		return tot
	})
}

func BenchmarkRealDataIntersects(b *testing.B) {
	benchmarkRealDataAggregate(b, func(bitmaps []*Bitmap) uint64 {
		tot := uint64(0)
		for i := 1; i < len(bitmaps); i++ {
			if bitmaps[i-1].Intersects(bitmaps[i]) {
				tot++
			}
		}
		return tot
	})
}

//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
)

// Lengths that exercise the NEON main loop (multiples of 8 words), the scalar
// tail (len % 8 != 0), the empty slice, one container, and enough words to run
// the counting accumulation through more than one block (a block is 1024
// iterations of 8 words, so 8192 words).
var bitsetCardNEONLengths = []int{
	0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129,
	1023, 1024, 1025, 2048, 8191, 8192, 8193, 9000,
}

// cardWordPattern returns the i-th word of one of the input shapes the kernels
// must handle: random, empty, full, alternating bits, and a single bit per word.
// The cardinality of a full word is 64, which is what pushes the 16-bit partial
// accumulators towards their bound.
func cardWordPattern(kind int, r *rand.Rand, i int) uint64 {
	switch kind {
	case 0:
		return r.Uint64()
	case 1:
		return 0
	case 2:
		return ^uint64(0)
	case 3:
		if i%2 == 0 {
			return 0x5555555555555555
		}
		return 0xAAAAAAAAAAAAAAAA
	default:
		return uint64(1) << (i & 63)
	}
}

func cardPatternWords(r *rand.Rand, n, kind int) []uint64 {
	s := make([]uint64, n)
	for i := range s {
		s[i] = cardWordPattern(kind, r, i)
	}
	return s
}

type bitsetCardKernel struct {
	name string
	fn   func(dst, a, b []uint64) uint64
	ref  func(dst, a, b []uint64) uint64
}

func bitsetCardKernels() []bitsetCardKernel {
	return []bitsetCardKernel{
		{"orCardSliceNEON", orCardSliceNEON, orCardSliceGo},
		{"andCardSliceNEON", andCardSliceNEON, andCardSliceGo},
	}
}

// The kernels are compared with the portable implementation of bitsetops.go --
// both the words they write and the cardinality they return -- over every input
// shape and length, and with the destination aliasing each source the way the
// container code does.
func TestNEONBitsetCardDifferential(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	for _, k := range bitsetCardKernels() {
		for _, kind := range []int{0, 1, 2, 3, 4} {
			for _, n := range bitsetCardNEONLengths {
				a := cardPatternWords(r, n, kind)
				b := cardPatternWords(r, n, (kind+1)%5)
				want := make([]uint64, n)
				wantCard := k.ref(want, a, b)

				got := make([]uint64, n)
				gotCard := k.fn(got, a, b)
				assert.Equalf(t, want, got, "%s len=%d pattern=%d", k.name, n, kind)
				assert.Equalf(t, wantCard, gotCard, "%s len=%d pattern=%d cardinality", k.name, n, kind)

				// dst == a, the in-place shape orBitmap/andBitmap use
				dst := make([]uint64, n)
				copy(dst, a)
				assert.Equalf(t, wantCard, k.fn(dst, dst, b),
					"%s len=%d pattern=%d cardinality, dst==a", k.name, n, kind)
				assert.Equalf(t, want, dst, "%s len=%d pattern=%d, dst==a", k.name, n, kind)

				// dst == b
				copy(dst, b)
				assert.Equalf(t, wantCard, k.fn(dst, a, dst),
					"%s len=%d pattern=%d cardinality, dst==b", k.name, n, kind)
				assert.Equalf(t, want, dst, "%s len=%d pattern=%d, dst==b", k.name, n, kind)
			}
		}
	}
}

// The dispatch wrappers must agree with the portable implementation both with
// NEON selected (always on arm64) and with the scalar fallback forced, and the
// fused cardinality must agree with writing and counting in two passes.
func TestNEONBitsetCardDispatch(t *testing.T) {
	saved := useNEON
	defer func() { useNEON = saved }()

	r := rand.New(rand.NewSource(7))
	for _, on := range []bool{false, true} {
		useNEON = on
		for _, n := range bitsetCardNEONLengths {
			a := randomWords(r, n)
			b := randomWords(r, n)

			want := make([]uint64, n)
			got := make([]uint64, n)

			wantCard := orCardSliceGo(want, a, b)
			gotCard := orCardSlice(got, a, b)
			assert.Equalf(t, want, got, "orCardSlice neon=%v len=%d", on, n)
			assert.Equalf(t, wantCard, gotCard, "orCardSlice neon=%v len=%d cardinality", on, n)
			assert.Equalf(t, wantCard, popcntSlice(got), "orCardSlice neon=%v len=%d vs two passes", on, n)

			wantCard = andCardSliceGo(want, a, b)
			gotCard = andCardSlice(got, a, b)
			assert.Equalf(t, want, got, "andCardSlice neon=%v len=%d", on, n)
			assert.Equalf(t, wantCard, gotCard, "andCardSlice neon=%v len=%d cardinality", on, n)
			assert.Equalf(t, wantCard, popcntSlice(got), "andCardSlice neon=%v len=%d vs two passes", on, n)
		}
	}
}

func benchBitsetCardKernel(b *testing.B, neon bool, fn func(dst, a, b []uint64) uint64) {
	if neon && !useNEON {
		b.Skip("NEON not available")
	}
	r := rand.New(rand.NewSource(1))
	x := randomWords(r, bitmapContainerSize)
	y := randomWords(r, bitmapContainerSize)
	dst := make([]uint64, bitmapContainerSize)
	var sink uint64
	b.SetBytes(int64(bitmapContainerSize * 8))
	for b.Loop() {
		sink = fn(dst, x, y)
	}
	_ = sink
}

func BenchmarkOrCardSlice1024NEON(b *testing.B)  { benchBitsetCardKernel(b, true, orCardSliceNEON) }
func BenchmarkOrCardSlice1024Go(b *testing.B)    { benchBitsetCardKernel(b, false, orCardSliceGo) }
func BenchmarkAndCardSlice1024NEON(b *testing.B) { benchBitsetCardKernel(b, true, andCardSliceNEON) }
func BenchmarkAndCardSlice1024Go(b *testing.B)   { benchBitsetCardKernel(b, false, andCardSliceGo) }

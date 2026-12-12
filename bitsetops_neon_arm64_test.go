//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
)

// Lengths that exercise the NEON main loop (multiples of 8 words), the scalar
// tail (len % 8 != 0), the empty slice, and one container plus one word.
var bitsetOpsNEONLengths = []int{
	0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129,
	1023, 1024, 1025,
}

// wordPattern returns the i-th word of one of the input shapes the kernels must
// handle: random, empty, full, alternating bits, and a single bit per word.
func wordPattern(kind int, r *rand.Rand, i int) uint64 {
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

func patternWords(r *rand.Rand, n, kind int) []uint64 {
	s := make([]uint64, n)
	for i := range s {
		s[i] = wordPattern(kind, r, i)
	}
	return s
}

type bitsetOpKernel struct {
	name string
	fn   func(dst, a, b []uint64)
	ref  func(dst, a, b []uint64)
}

func bitsetOpKernels() []bitsetOpKernel {
	return []bitsetOpKernel{
		{"orSliceNEON", orSliceNEON, orSliceGo},
		{"andSliceNEON", andSliceNEON, andSliceGo},
		{"xorSliceNEON", xorSliceNEON, xorSliceGo},
		{"andNotSliceNEON", andNotSliceNEON, andNotSliceGo},
	}
}

// The kernels are compared with the portable implementation of bitsetops.go over
// every input shape and length, and with the destination aliasing each source the
// way the container code does.
func TestNEONBitsetOpsDifferential(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	for _, k := range bitsetOpKernels() {
		for _, kind := range []int{0, 1, 2, 3, 4} {
			for _, n := range bitsetOpsNEONLengths {
				a := patternWords(r, n, kind)
				b := patternWords(r, n, (kind+1)%5)
				want := make([]uint64, n)
				k.ref(want, a, b)

				got := make([]uint64, n)
				k.fn(got, a, b)
				assert.Equalf(t, want, got, "%s len=%d pattern=%d", k.name, n, kind)

				// dst == a, the in-place shape used by orBitmap/andNotBitmap
				dst := make([]uint64, n)
				copy(dst, a)
				k.fn(dst, dst, b)
				assert.Equalf(t, want, dst, "%s len=%d pattern=%d dst==a", k.name, n, kind)

				// dst == b
				copy(dst, b)
				k.fn(dst, a, dst)
				assert.Equalf(t, want, dst, "%s len=%d pattern=%d dst==b", k.name, n, kind)
			}
		}
	}
}

// The dispatch wrappers must agree with the portable implementation both with
// NEON selected (always on arm64) and with the scalar fallback forced.
func TestNEONBitsetOpsDispatch(t *testing.T) {
	saved := useNEON
	defer func() { useNEON = saved }()

	r := rand.New(rand.NewSource(7))
	for _, on := range []bool{false, true} {
		useNEON = on
		for _, n := range bitsetOpsNEONLengths {
			a := randomWords(r, n)
			b := randomWords(r, n)

			want := make([]uint64, n)
			got := make([]uint64, n)

			orSliceGo(want, a, b)
			orSlice(got, a, b)
			assert.Equalf(t, want, got, "orSlice neon=%v len=%d", on, n)

			andSliceGo(want, a, b)
			andSlice(got, a, b)
			assert.Equalf(t, want, got, "andSlice neon=%v len=%d", on, n)

			xorSliceGo(want, a, b)
			xorSlice(got, a, b)
			assert.Equalf(t, want, got, "xorSlice neon=%v len=%d", on, n)

			andNotSliceGo(want, a, b)
			andNotSlice(got, a, b)
			assert.Equalf(t, want, got, "andNotSlice neon=%v len=%d", on, n)
		}
	}
}

func benchBitsetOpKernel(b *testing.B, neon bool, fn func(dst, a, b []uint64)) {
	if neon && !useNEON {
		b.Skip("NEON not available")
	}
	benchBitsetOp(b, fn)
}

func BenchmarkOrSlice1024NEON(b *testing.B)     { benchBitsetOpKernel(b, true, orSliceNEON) }
func BenchmarkOrSlice1024Go(b *testing.B)       { benchBitsetOpKernel(b, false, orSliceGo) }
func BenchmarkAndSlice1024NEON(b *testing.B)    { benchBitsetOpKernel(b, true, andSliceNEON) }
func BenchmarkAndSlice1024Go(b *testing.B)      { benchBitsetOpKernel(b, false, andSliceGo) }
func BenchmarkXorSlice1024NEON(b *testing.B)    { benchBitsetOpKernel(b, true, xorSliceNEON) }
func BenchmarkXorSlice1024Go(b *testing.B)      { benchBitsetOpKernel(b, false, xorSliceGo) }
func BenchmarkAndNotSlice1024NEON(b *testing.B) { benchBitsetOpKernel(b, true, andNotSliceNEON) }
func BenchmarkAndNotSlice1024Go(b *testing.B)   { benchBitsetOpKernel(b, false, andNotSliceGo) }

//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"fmt"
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

// bitsetOpsNEONBenchLengths is the length sweep the dispatch threshold is decided
// on. It steps one word at a time through the region where the portable loop and
// the kernel can trade places: below one main-loop iteration only the kernel's
// scalar tail would run, and the crossover is not at a round number. A bitmap
// container is 1024 words, which is what the kernels are built for.
var bitsetOpsNEONBenchLengths = []int{1, 2, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 1024}

func benchBitsetOpWords(b *testing.B, n int, fn func(dst, a, c []uint64)) {
	r := rand.New(rand.NewSource(1))
	a := randomWords(r, n)
	c := randomWords(r, n)
	dst := make([]uint64, n)
	b.SetBytes(int64(n * 8))
	for b.Loop() {
		fn(dst, a, c)
	}
}

// benchBitsetOpSweep runs one word write over every length in the sweep, one
// sub-benchmark per length.
func benchBitsetOpSweep(b *testing.B, fn func(dst, a, c []uint64)) {
	for _, n := range bitsetOpsNEONBenchLengths {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			benchBitsetOpWords(b, n, fn)
		})
	}
}

// The or write three ways over the sweep: through the dispatch function the
// container code calls, straight into the kernel, and through the portable loop
// the dispatch function falls back to. Comparing the three says what a call into
// asm costs a short slice, which is what the threshold in
// bitsetops_neon_arm64.go keeps out of the kernel.
func BenchmarkOrSliceDispatch(b *testing.B) { benchBitsetOpSweep(b, orSlice) }
func BenchmarkOrSliceKernel(b *testing.B)   { benchBitsetOpSweep(b, orSliceNEON) }
func BenchmarkOrSlicePortable(b *testing.B) { benchBitsetOpSweep(b, orSliceGo) }

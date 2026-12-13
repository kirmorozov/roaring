//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import (
	"math/bits"
	"testing"
)

// The SVE decoder of fillarray_sve_arm64.s and the scalar loop it replaces must
// agree on every input, at every vector length. withTiers runs f for the scalar
// loop and, on hardware that has SVE, for the SVE kernel: the gate is a
// variable precisely so that both paths can be exercised on one machine.
//
// The Spark runs the SVE tier natively at VL=128; rg-g3 runs the same tests
// under qemu as a Neoverse V1, which is SVE1 at VL=256.
func withTiers(t *testing.T, f func(t *testing.T, tier string)) {
	t.Helper()
	saved := useSVEFillArray
	t.Cleanup(func() { useSVEFillArray = saved })

	t.Run("scalar", func(t *testing.T) {
		useSVEFillArray = false
		f(t, "scalar")
	})
	if hasSVE {
		t.Run("sve", func(t *testing.T) {
			useSVEFillArray = true
			f(t, "sve")
		})
	}
}

// fillWordPattern builds a 1024-word bitmap container from a per-word recipe.
func fillWordPattern(t *testing.T, name string, word func(index int) uint64) {
	t.Helper()
	words := make([]uint64, maxCapacity/64)
	for i := range words {
		words[i] = word(i)
	}
	bc := &bitmapContainer{bitmap: words}
	for i := range words {
		bc.cardinality += bits.OnesCount64(words[i])
	}
	want := wordsToValues(words)

	withTiers(t, func(t *testing.T, tier string) {
		got := make([]uint16, len(want))
		bc.fillArray(got)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s (%s): at %d got %d want %d", name, tier, i, got[i], want[i])
			}
		}
	})
}

// TestFillArrayWordPatterns walks the shapes the kernel branches on: empty
// words, full words, bits on either side of the chunk boundary (8 bits at
// VL=128, 16 at VL=256), and words with a single bit, which take the scalar
// shortcut inside the kernel.
func TestFillArrayWordPatterns(t *testing.T) {
	patterns := []struct {
		name string
		word func(index int) uint64
	}{
		{"empty", func(int) uint64 { return 0 }},
		{"allOnes", func(int) uint64 { return ^uint64(0) }},
		{"lowBit", func(int) uint64 { return 1 }},
		{"highBit", func(int) uint64 { return 1 << 63 }},
		{"chunkBoundary", func(int) uint64 { return 0x000000000000FFFE }},
		{"every8th", func(int) uint64 { return 0x8080808080808080 }},
		{"alternating", func(int) uint64 { return 0x5555555555555555 }},
		{"pairs", func(int) uint64 { return 0x3333333333333333 }},
		{"upperHalf", func(int) uint64 { return 0xFFFFFFFF00000000 }},
		{"lowerHalf", func(int) uint64 { return 0x00000000FFFFFFFF }},
		{"perWordBit", func(i int) uint64 { return 1 << uint(i&63) }},
		{"perWordTwoBits", func(i int) uint64 {
			return 1<<uint(i&63) | 1<<uint((i*7+3)&63)
		}},
		{"perWordThreeBits", func(i int) uint64 {
			return 1<<uint(i&63) | 1<<uint((i*3+1)&63) | 1<<uint((i*11+5)&63)
		}},
		{"sparseEveryNinthWord", func(i int) uint64 {
			if i%9 == 0 {
				return 1 << uint(i&63)
			}
			return 0
		}},
		{"lastWordOnly", func(i int) uint64 {
			if i == maxCapacity/64-1 {
				return ^uint64(0)
			}
			return 0
		}},
		{"firstAndLast", func(i int) uint64 {
			if i == 0 || i == maxCapacity/64-1 {
				return 0xF0F0F0F0F0F0F0F0
			}
			return 0
		}},
	}
	for _, p := range patterns {
		fillWordPattern(t, p.name, p.word)
	}
}

// TestFillArrayDensities compares the tiers over the whole density range the
// callers can produce, from an empty container to a full one.
func TestFillArrayDensities(t *testing.T) {
	for _, density := range []int{0, 1, 2, 3, 5, 10, 25, 50, 75, 90, 99, 100} {
		words := make([]uint64, maxCapacity/64)
		// A deterministic, position-dependent rule, so that a failure is
		// reproducible and the pattern is not a long run of identical words.
		for v := 0; v < maxCapacity; v++ {
			if uint32(v)*2654435761%100 < uint32(density) {
				words[v/64] |= 1 << uint(v&63)
			}
		}
		bc := &bitmapContainer{bitmap: words}
		for _, w := range words {
			bc.cardinality += bits.OnesCount64(w)
		}
		want := wordsToValues(words)

		withTiers(t, func(t *testing.T, tier string) {
			got := make([]uint16, len(want))
			bc.fillArray(got)
			if len(got) != len(want) {
				t.Fatalf("density %d%% (%s): got %d values, want %d", density, tier, len(got), len(want))
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("density %d%% (%s): at %d got %d want %d", density, tier, i, got[i], want[i])
				}
			}
		})
	}
}

// TestFillArrayRanges compares the tiers on containers made of runs of
// consecutive values, the shape AddRange produces. Whole words are set end to
// end there, which both strategies handle by storing a chunk of values with the
// vector unit, so the run boundaries are what has to be right: a run that stops
// short of a word, one that starts in the middle of a chunk, and runs long
// enough to reach the strategy switch.
func TestFillArrayRanges(t *testing.T) {
	spans := func(starts []int, length int) [][2]int {
		out := make([][2]int, 0, len(starts))
		for _, start := range starts {
			end := start + length
			if end > maxCapacity {
				end = maxCapacity
			}
			out = append(out, [2]int{start, end})
		}
		return out
	}

	type testCase struct {
		name  string
		spans [][2]int
	}
	starts := []int{0, 1, 7, 8, 9, 63, 64, 65, 127, 255, 256, 257, 1023, 4095, 32767, 32700}
	cases := []testCase{{"empty", nil}}
	for _, length := range []int{1, 7, 8, 9, 63, 64, 65, 127, 128, 255, 256, 257, 1000, 5000, 32768, 65535} {
		cases = append(cases, testCase{"run" + itoaFill(length), spans(starts, length)})
	}
	// Runs of a word with a word of nothing in between, so that a full word
	// shares its group of four with empty ones, and the same at four words.
	cases = append(cases,
		testCase{"runs64gap64", spans(multiplied(128, 512, 0), 64)},
		testCase{"runs256gap256", spans(multiplied(512, 128, 0), 256)},
		// The same four-full-words shape again, but kept well under the
		// density switch so that it runs in the word strategy, where a group
		// of four full words takes the vector-store path; the case above is
		// dense enough to go through the chunked strategy instead. The
		// second one puts its runs at a word offset of three, so full groups
		// are flanked by groups holding partial words.
		testCase{"full4word", spans(multiplied(1024, 16, 0), 256)},
		testCase{"full4wordOffset", spans(multiplied(1024, 16, 192), 384)},
		testCase{"tail", spans([]int{maxCapacity - 33}, 33)},
	)

	for _, tc := range cases {
		words := make([]uint64, maxCapacity/64)
		card := 0
		for _, sp := range tc.spans {
			for v := sp[0]; v < sp[1]; v++ {
				if words[v>>6]&(1<<uint(v&63)) == 0 {
					words[v>>6] |= 1 << uint(v&63)
					card++
				}
			}
		}
		bc := &bitmapContainer{bitmap: words, cardinality: card}
		want := wordsToValues(words)

		withTiers(t, func(t *testing.T, tier string) {
			got := make([]uint16, len(want))
			bc.fillArray(got)
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("%s (%s): at %d got %d want %d", tc.name, tier, i, got[i], want[i])
				}
			}
		})
	}
}

// multiplied returns count multiples of step, for building runs that repeat
// across the container.
func multiplied(step, count, start int) []int {
	out := make([]int, 0, count)
	for i := 0; i < count; i++ {
		out = append(out, start+i*step)
	}
	return out
}

// TestFillArrayShortDestination checks the contract the amd64 kernels have too:
// a destination that is too short must not be written past its end. The kernel
// returns false and the caller's scalar loop panics at the slice bound; memory
// behind the slice must stay untouched either way.
func TestFillArrayShortDestination(t *testing.T) {
	const guard = 129

	words := func(kind int) []uint64 {
		w := make([]uint64, maxCapacity/64)
		for i := range w {
			switch kind {
			case 0: // isolated bits, one per word
				w[i] = 1 << uint(i&63)
			case 1: // a full word every eighth
				if i%8 == 0 {
					w[i] = ^uint64(0)
				}
			case 2: // dense, three bits per word
				w[i] = 1<<uint(i&63) | 1<<uint((i*3+1)&63) | 1<<uint((i*11+5)&63)
			case 3: // two bits in the low chunk of every word
				w[i] = 3
			}
		}
		return w
	}

	for kind := 0; kind < 4; kind++ {
		bitmap := words(kind)
		card := 0
		for _, w := range bitmap {
			card += bits.OnesCount64(w)
		}
		for _, short := range []int{1, 2, 15, 16, 17, 63, 64, 65, 128, 129} {
			if short > card {
				continue
			}
			short := short
			withTiers(t, func(t *testing.T, tier string) {
				buf := make([]uint16, card+guard)
				for i := range buf {
					buf[i] = 0xBEEF
				}
				bc := &bitmapContainer{bitmap: bitmap, cardinality: card}
				func() {
					defer func() {
						if recover() == nil {
							t.Errorf("kind %d short by %d (%s): expected a panic", kind, short, tier)
						}
					}()
					bc.fillArray(buf[:card-short])
				}()
				for i := card - short; i < len(buf); i++ {
					if buf[i] != 0xBEEF {
						t.Fatalf("kind %d short by %d (%s): wrote %#x at index %d, past the slice",
							kind, short, tier, buf[i], i)
					}
				}
			})
		}
	}
}

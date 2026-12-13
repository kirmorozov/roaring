//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import "testing"

// withOpTiers runs f for the scalar loops of util.go and, on hardware that has
// SVE, for the kernel of fillarray_ops_sve_arm64.s. The gate is a variable
// precisely so that both paths can be exercised on one machine.
//
// The Spark runs the SVE tier natively at VL=128; rg-g3 runs the same tests
// under qemu as a Neoverse V1, which is SVE1 at VL=256.
func withOpTiers(t *testing.T, f func(t *testing.T, tier string)) {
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

// opsNames names the three decoders; opsCall runs one of them through the call
// site in util.go, so that the gate itself is covered too.
var opsNames = []string{"and", "andNot", "xor"}

func opsCall(t *testing.T, op int, got []uint16, a, b []uint64) {
	t.Helper()
	switch op {
	case opsAnd:
		fillArrayAND(got, a, b)
	case opsAndNot:
		fillArrayANDNOT(got, a, b)
	case opsXor:
		fillArrayXOR(got, a, b)
	default:
		t.Fatalf("unknown op %d", op)
	}
}

// opsExpected is the answer on its own terms: the values of the combined bitmap,
// found by asking every bit in turn rather than by the trailing-zero trick both
// implementations use.
func opsExpected(a, b []uint64, op int) []uint16 {
	out := make([]uint16, 0, 2*len(a))
	for k := range a {
		var w uint64
		switch op {
		case opsAnd:
			w = a[k] & b[k]
		case opsAndNot:
			w = a[k] &^ b[k]
		default:
			w = a[k] ^ b[k]
		}
		for bit := 0; bit < 64; bit++ {
			if w&(1<<uint(bit)) != 0 {
				out = append(out, uint16(k*64+bit))
			}
		}
	}
	return out
}

// checkOpsPair compares both paths for one pair of bitmaps, over the three
// operations and the given word counts. The counts must include one that is not
// a multiple of four, which is the only way the kernel's last few words go one
// at a time.
func checkOpsPair(t *testing.T, name string, a, b []uint64, lengths []int) {
	t.Helper()
	for _, n := range lengths {
		if n > len(a) {
			continue
		}
		a, b := a[:n], b[:n]
		for op := range opsNames {
			want := opsExpected(a, b, op)
			withOpTiers(t, func(t *testing.T, tier string) {
				got := make([]uint16, len(want))
				opsCall(t, op, got, a, b)
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%s/%s/%d words (%s): at %d got %d want %d",
							name, opsNames[op], n, tier, i, got[i], want[i])
					}
				}
			})
		}
	}
}

// groupLengths exercises every shape the group loop can end on: whole groups,
// and one, two and three words over the last group boundary.
var groupLengths = []int{maxCapacity / 64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 1023}

// TestFillArrayOpsWordPairs walks the shapes the kernel branches on: pairs whose
// four-word groups are empty, full or mixed, words set end to end (which the
// vector unit stores), and bits on either side of the chunk boundary.
func TestFillArrayOpsWordPairs(t *testing.T) {
	const words = maxCapacity / 64
	const all = ^uint64(0)

	pairs := []struct {
		name string
		a, b func(index int) uint64
	}{
		{"bothEmpty", func(int) uint64 { return 0 }, func(int) uint64 { return 0 }},
		{"bothFull", func(int) uint64 { return all }, func(int) uint64 { return all }},
		{"aFull", func(int) uint64 { return all }, func(int) uint64 { return 0 }},
		{"bFull", func(int) uint64 { return 0 }, func(int) uint64 { return all }},
		{"identical", func(i int) uint64 { return 1 << uint(i&63) }, func(i int) uint64 { return 1 << uint(i&63) }},
		{"disjoint", func(int) uint64 { return 0xF0F0F0F0F0F0F0F0 }, func(int) uint64 { return 0x0F0F0F0F0F0F0F0F }},
		{"overlapOneBit", func(int) uint64 { return 0x000000000000FF00 }, func(int) uint64 { return 0x00000000FF000000 }},
		{"chunkBoundary", func(int) uint64 { return 0x000000000000FFFE }, func(int) uint64 { return 0x8000000000000001 }},
		{"alternating", func(int) uint64 { return 0x5555555555555555 }, func(int) uint64 { return 0xAAAAAAAAAAAAAAAA }},
		{"every8th", func(int) uint64 { return 0x8080808080808080 }, func(int) uint64 { return 0x0F0F0F0F0F0F0F0F }},
		{"perWordBit", func(i int) uint64 { return 1 << uint(i&63) }, func(i int) uint64 { return 1 << uint((i*31+7)&63) }},
		{"fullWordEvery8th", func(i int) uint64 {
			if i%8 == 0 {
				return all
			}
			return 0
		}, func(int) uint64 { return 0 }},
		{"fullWordBothEvery8th", func(i int) uint64 {
			if i%8 == 0 {
				return all
			}
			return 0
		}, func(i int) uint64 {
			if i%8 == 0 {
				return all
			}
			return 3
		}},
		{"groupMixed", func(i int) uint64 {
			switch i % 4 {
			case 0:
				return all
			case 1:
				return 0
			case 2:
				return 1 << uint(i&63)
			}
			return all
		}, func(i int) uint64 {
			switch i % 4 {
			case 0:
				return all
			case 1:
				return 1 << uint(i&63)
			case 2:
				return 0
			}
			return 0
		}},
		{"onlyLastWord", func(i int) uint64 {
			if i == words-1 {
				return 0xF0F0F0F0F0F0F0F0
			}
			return 0
		}, func(i int) uint64 {
			if i == words-1 {
				return 0xFF00FF00FF00FF00
			}
			return 0
		}},
		{"onlyFirstWord", func(i int) uint64 {
			if i == 0 {
				return all
			}
			return 0
		}, func(i int) uint64 {
			if i == 0 {
				return 1
			}
			return 0
		}},
	}

	for _, p := range pairs {
		a := make([]uint64, words)
		b := make([]uint64, words)
		for i := range a {
			a[i] = p.a(i)
			b[i] = p.b(i)
		}
		checkOpsPair(t, p.name, a, b, groupLengths)
	}
}

// TestFillArrayOpsDensities compares both paths over the densities a pair of
// containers can have, from both empty to both full. The two bitmaps use
// different rules, so their overlap and their difference are both interesting.
func TestFillArrayOpsDensities(t *testing.T) {
	lengths := []int{maxCapacity / 64, 5}
	for _, densityA := range []int{0, 1, 3, 10, 50, 90, 100} {
		for _, densityB := range []int{0, 1, 3, 10, 50, 90, 100} {
			a := make([]uint64, maxCapacity/64)
			b := make([]uint64, maxCapacity/64)
			for v := 0; v < maxCapacity; v++ {
				if uint32(v)*2654435761%100 < uint32(densityA) {
					a[v>>6] |= 1 << uint(v&63)
				}
				if uint32(v+7919)*2654435761%100 < uint32(densityB) {
					b[v>>6] |= 1 << uint(v&63)
				}
			}
			checkOpsPair(t, "d"+itoaFill(densityA)+"x"+itoaFill(densityB), a, b, lengths)
		}
	}
}

// TestFillArrayOpsRanges uses containers made of runs of consecutive values, the
// shape AddRange produces: there the combined words are set end to end, which is
// what the kernel's vector store is for, and the run boundaries fall on words,
// chunks and groups of four words.
func TestFillArrayOpsRanges(t *testing.T) {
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
	marked := func(spans [][2]int) []uint64 {
		w := make([]uint64, maxCapacity/64)
		for _, sp := range spans {
			for v := sp[0]; v < sp[1]; v++ {
				w[v>>6] |= 1 << uint(v&63)
			}
		}
		return w
	}

	lengths := []int{maxCapacity / 64, 6, 7}
	starts := []int{0, 1, 7, 8, 9, 63, 64, 65, 127, 255, 256, 257, 1023, 4095, 32767}
	for _, length := range []int{1, 8, 63, 64, 65, 257, 1000} {
		a := marked(spans(starts, length))
		b := marked(spans(shifted(starts, 3), length))
		checkOpsPair(t, "runs"+itoaFill(length), a, b, lengths)
	}
	// Long runs, so that combined words are full: one container is large parts
	// of the range set end to end, the other the whole range.
	checkOpsPair(t, "longRuns",
		marked([][2]int{{0, 20000}, {30000, 45000}}),
		marked([][2]int{{0, maxCapacity}}), lengths)
	checkOpsPair(t, "longRunsAgainstOffset",
		marked([][2]int{{0, 20000}, {30000, 45000}}),
		marked([][2]int{{1, 20001}, {30001, 45001}}), lengths)
}

// shifted moves every span start by d.
func shifted(starts []int, d int) []int {
	out := make([]int, 0, len(starts))
	for _, s := range starts {
		out = append(out, s+d)
	}
	return out
}

// TestFillArrayOpsShortDestination checks the contract the amd64 kernels have
// too: a destination that is too short must not be written past its end. The
// kernel returns false and the caller's scalar loop panics at the slice bound;
// memory behind the slice must stay untouched either way.
func TestFillArrayOpsShortDestination(t *testing.T) {
	const guard = 129
	const words = maxCapacity / 64

	pair := func(kind int) ([]uint64, []uint64) {
		a := make([]uint64, words)
		b := make([]uint64, words)
		for i := range a {
			switch kind {
			case 0: // one bit per word in both, so AND has one per word too
				a[i] = 1 << uint(i&63)
				b[i] = 1 << uint(i&63)
			case 1: // a full word every eighth, in both
				if i%8 == 0 {
					a[i] = ^uint64(0)
					b[i] = ^uint64(0)
				}
			case 2: // dense, and the other bitmap lets all of it through
				a[i] = 1<<uint(i&63) | 1<<uint((i*3+1)&63) | 1<<uint((i*11+5)&63)
				b[i] = ^uint64(0)
			case 3: // ANDNOT of a full bitmap and one bit per word
				a[i] = ^uint64(0)
				b[i] = 1 << uint(i&63)
			}
		}
		return a, b
	}

	for kind := 0; kind < 4; kind++ {
		a, b := pair(kind)
		for op := range opsNames {
			want := opsExpected(a, b, op)
			if len(want) < 200 {
				continue // nothing interesting to be short of
			}
			for _, short := range []int{1, 2, 63, 64, 65, 128, 129, 1000} {
				short := short
				withOpTiers(t, func(t *testing.T, tier string) {
					buf := make([]uint16, len(want)+guard)
					for i := range buf {
						buf[i] = 0xBEEF
					}
					func() {
						defer func() {
							if recover() == nil {
								t.Errorf("kind %d/%s short by %d (%s): expected a panic",
									kind, opsNames[op], short, tier)
							}
						}()
						opsCall(t, op, buf[:len(want)-short], a, b)
					}()
					for i := len(want) - short; i < len(buf); i++ {
						if buf[i] != 0xBEEF {
							t.Fatalf("kind %d/%s short by %d (%s): wrote %#x at index %d, past the slice",
								kind, opsNames[op], short, tier, buf[i], i)
						}
					}
				})
			}
		}
	}
}

// TestFillArrayOpsMatchesContainers runs the three decoders through the
// containers that call them, so that a kernel that disagrees with the rest of
// the library about what AND, ANDNOT and XOR mean is caught where it is used.
func TestFillArrayOpsMatchesContainers(t *testing.T) {
	specs := []struct {
		name  string
		a, b  int
		op    int
		calls func(x, y *bitmapContainer) container
	}{
		{"and", 100, 100, opsAnd, (*bitmapContainer).andBitmap},
		{"andWide", 4096, 4096, opsAnd, (*bitmapContainer).andBitmap},
		{"andNot", 4096, 100, opsAndNot, (*bitmapContainer).andNotBitmap},
		{"andNotWide", 4096, 4096, opsAndNot, (*bitmapContainer).andNotBitmap},
		{"xor", 3, 3, opsXor, (*bitmapContainer).ixorBitmap},
		{"xorNarrow", 100, 1, opsXor, (*bitmapContainer).ixorBitmap},
	}
	for _, spec := range specs {
		spec := spec
		x0 := fillArrayTestBitmap(spec.a, 11)
		y := fillArrayTestBitmap(spec.b, 22)
		want := opsExpected(x0.bitmap, y.bitmap, spec.op)
		withOpTiers(t, func(t *testing.T, tier string) {
			// ixorBitmap works in place, so each tier starts from a copy.
			x := newBitmapContainer()
			copy(x.bitmap, x0.bitmap)
			x.cardinality = x0.cardinality
			got := spec.calls(x, y)
			ac, ok := got.(*arrayContainer)
			if !ok {
				t.Fatalf("%s (%s): expected an array container, got %T", spec.name, tier, got)
			}
			if len(ac.content) != len(want) {
				t.Fatalf("%s (%s): got %d values, want %d", spec.name, tier, len(ac.content), len(want))
			}
			for i := range want {
				if ac.content[i] != want[i] {
					t.Fatalf("%s (%s): at %d got %d want %d",
						spec.name, tier, i, ac.content[i], want[i])
				}
			}
		})
	}
}

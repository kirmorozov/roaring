//go:build (!amd64 || appengine) && (!arm64 || gccgo || appengine)
// +build !amd64 appengine
// +build !arm64 gccgo appengine

package roaring

// Portable entry points for the Card variants, which write dst[i] = a[i] op b[i]
// and return the population count of what they wrote. arm64 gets them from
// bitsetops_card_neon_arm64.go and amd64 from bitsetops_avx512_amd64.go; this
// file covers every other target, plus arm64 under gccgo (which does not assemble
// the NEON kernels) and appengine builds, where neither accelerated file is
// compiled.

func orCardSlice(dst, a, b []uint64) uint64  { return orCardSliceGo(dst, a, b) }
func andCardSlice(dst, a, b []uint64) uint64 { return andCardSliceGo(dst, a, b) }

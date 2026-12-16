//go:build (!amd64 || appengine) && (!arm64 || gccgo || appengine)
// +build !amd64 appengine
// +build !arm64 gccgo appengine

package roaring

// Portable entry points for the plain bitmap-container word writes. arm64 gets
// them from bitsetops_neon_arm64.go and amd64 from
// bitsetops_avx512_amd64.go; this file covers every other target, plus arm64
// under gccgo (which does not assemble the NEON kernels) and appengine builds,
// where neither accelerated file is compiled.

func orSlice(dst, a, b []uint64)     { orSliceGo(dst, a, b) }
func andSlice(dst, a, b []uint64)    { andSliceGo(dst, a, b) }
func xorSlice(dst, a, b []uint64)    { xorSliceGo(dst, a, b) }
func andNotSlice(dst, a, b []uint64) { andNotSliceGo(dst, a, b) }

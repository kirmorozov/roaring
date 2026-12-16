//go:build !amd64 || appengine
// +build !amd64 appengine

package roaring

func orCardSlice(dst, a, b []uint64) uint64  { return orCardSliceGo(dst, a, b) }
func andCardSlice(dst, a, b []uint64) uint64 { return andCardSliceGo(dst, a, b) }

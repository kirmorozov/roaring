//go:build !arm64 || gccgo || appengine
// +build !arm64 gccgo appengine

package roaring

// sve2Union2by2Cardinality has no kernel on this build, so the union
// cardinality is counted by the portable merge in setutil.go. The function is
// inlined away and the caller is the plain merge.
func sve2Union2by2Cardinality(set1, set2 []uint16) (n int, ok bool) {
	return 0, false
}

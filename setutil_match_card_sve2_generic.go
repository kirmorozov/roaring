//go:build !arm64 || gccgo || appengine
// +build !arm64 gccgo appengine

package roaring

// Every architecture without the SVE2 tier, and the arm64 build tags that
// exclude assembly, ends up here: the hook reports that no kernel applies and
// the caller uses the pure-Go merge from setutil.go. It is small enough to
// inline away, so the Go path costs what it cost before.

// A negative index is how the hook says "no kernel": the caller then merges the
// whole pair with the Go implementation, exactly as it did before. This is
// inlined away, so the Go path costs what it cost before.
func sve2IntersectCard(set1, set2 []uint16) (count, i, j int) {
	return 0, -1, -1
}

//go:build !arm64 || gccgo || appengine
// +build !arm64 gccgo appengine

package roaring

// Every architecture without the SVE2 tier, and the arm64 build tags that
// exclude assembly, ends up here: the hook reports that no kernel applies and
// the caller uses the pure-Go merge from setutil.go. Both functions are small
// enough to inline away, so the Go path costs what it cost before.

// A negative index is how the hook says "no kernel".
func sve2ExclusiveUnion(set1, set2 []uint16, buffer []uint16) (pos, i, j int) {
	return 0, -1, -1
}

// Without a kernel there is nothing worth trying, whatever the sizes are.
func sve2XorWorthTrying(set1, set2 []uint16) bool {
	return false
}

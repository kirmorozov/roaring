//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

package roaring

import "golang.org/x/sys/cpu"

// hasSVE and hasSVE2 select the SVE and SVE2 arm64 kernels. They are variables,
// not constants, so tests can exercise every tier on hardware that has them.
var (
	hasSVE  = cpu.ARM64.HasSVE
	hasSVE2 = cpu.ARM64.HasSVE2
)

//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// NEON (Advanced SIMD) kernels that combine a bitmap-container word
// operation with the population count of its result, the arm64 counterpart
// of the Card entry points in bitsetops_avx512_amd64.s. Each routine writes
// dst[i] = a[i] op b[i] over len(dst) words and returns the number of set
// bits written, so a container operation that needs both makes one pass over
// the container instead of two.
//
// NEON is mandatory in the ARMv8-A baseline that every arm64 CPU implements,
// so unlike the amd64 AVX-512 code there is no runtime feature check: these
// routines are always used on arm64 (see bitsetops_card_neon_arm64.go). The
// pure-Go versions in bitsetops.go stay in use on other architectures, under
// gccgo and on appengine, which compile bitsetops_generic_card.go instead.
//
// Algorithm: the same 8-words-per-iteration VLD1, boolean, VST1 shape as
// bitsetops_neon_arm64.s, followed by the counting and accumulation of
// popcnt_neon_arm64.s. Per iteration the result registers are popcounted by
// byte with VCNT, folded pairwise with VADD into one register (a byte lane
// then holds the counts of 32 bits at most, so it stays below 33), and
// widened into two 16-bit partial registers with VUADDW and VUADDW2. A block
// runs at most 1024 iterations, where a 16-bit partial lane reaches 1024*32
// = 32768, short of overflow. At the end of a block the partials are widened
// into a 32-bit accumulator and re-zeroed, and once all words are done one
// VUADDLV plus a scalar add produces the result. A container is 1024 words =
// 128 iterations, so the drain and the reduce each run once. The last
// len(dst)%8 words are counted one at a time with a single-register VCNT and
// VUADDLV.

// func orCardSliceNEON(dst, a, b []uint64) uint64
// Or over a whole slice with the cardinality of the result: dst[i] = a[i] |
// b[i] for every i in dst, returning the number of set bits written.
TEXT ·orCardSliceNEON(SB), NOSPLIT, $0-80
	MOVD	dst_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	dst_len+8(FP), R3
	VEOR	V17.B16, V17.B16, V17.B16
	VEOR	V16.B16, V16.B16, V16.B16
	VEOR	V18.B16, V18.B16, V18.B16
	MOVD	$0, R6
	LSR	$3, R3, R4
	CBZ	R4, orCardSliceNEON_tail
orCardSliceNEON_block:
	MOVD	$1024, R5
	CMP	R5, R4
	BHS	orCardSliceNEON_inner
	MOVD	R4, R5
orCardSliceNEON_inner:
	SUB	R5, R4, R4
orCardSliceNEON_loop:
	VLD1.P	64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P	64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	VORR	V4.B16, V0.B16, V0.B16
	VORR	V5.B16, V1.B16, V1.B16
	VORR	V6.B16, V2.B16, V2.B16
	VORR	V7.B16, V3.B16, V3.B16
	VST1.P	[V0.B16, V1.B16, V2.B16, V3.B16], 64(R0)
	VCNT	V0.B16, V0.B16
	VCNT	V1.B16, V1.B16
	VCNT	V2.B16, V2.B16
	VCNT	V3.B16, V3.B16
	VADD	V1.B16, V0.B16, V0.B16
	VADD	V3.B16, V2.B16, V2.B16
	VADD	V2.B16, V0.B16, V0.B16
	VUADDW	V0.B8, V16.H8, V16.H8
	VUADDW2	V0.B16, V18.H8, V18.H8
	SUBS	$1, R5, R5
	BNE	orCardSliceNEON_loop
	VUADDW	V16.H4, V17.S4, V17.S4
	VUADDW2	V16.H8, V17.S4, V17.S4
	VUADDW	V18.H4, V17.S4, V17.S4
	VUADDW2	V18.H8, V17.S4, V17.S4
	VEOR	V16.B16, V16.B16, V16.B16
	VEOR	V18.B16, V18.B16, V18.B16
	CBNZ	R4, orCardSliceNEON_block
	VUADDLV	V17.S4, V0
	VMOV	V0.D[0], R7
	ADD	R7, R6, R6
orCardSliceNEON_tail:
	AND	$7, R3, R3
	CBZ	R3, orCardSliceNEON_end
orCardSliceNEON_tail_loop:
	VLD1.P	8(R1), [V0.D1]
	VLD1.P	8(R2), [V1.D1]
	VORR	V1.B16, V0.B16, V0.B16
	VST1.P	[V0.D1], 8(R0)
	VCNT	V0.B8, V0.B8
	VUADDLV	V0.B8, V0
	VMOV	V0.S[0], R7
	ADD	R7, R6, R6
	SUBS	$1, R3, R3
	BNE	orCardSliceNEON_tail_loop
orCardSliceNEON_end:
	MOVD	R6, ret+72(FP)
	RET

// func andCardSliceNEON(dst, a, b []uint64) uint64
// And over a whole slice with the cardinality of the result: dst[i] = a[i] &
// b[i] for every i in dst, returning the number of set bits written.
TEXT ·andCardSliceNEON(SB), NOSPLIT, $0-80
	MOVD	dst_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	dst_len+8(FP), R3
	VEOR	V17.B16, V17.B16, V17.B16
	VEOR	V16.B16, V16.B16, V16.B16
	VEOR	V18.B16, V18.B16, V18.B16
	MOVD	$0, R6
	LSR	$3, R3, R4
	CBZ	R4, andCardSliceNEON_tail
andCardSliceNEON_block:
	MOVD	$1024, R5
	CMP	R5, R4
	BHS	andCardSliceNEON_inner
	MOVD	R4, R5
andCardSliceNEON_inner:
	SUB	R5, R4, R4
andCardSliceNEON_loop:
	VLD1.P	64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P	64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	VAND	V4.B16, V0.B16, V0.B16
	VAND	V5.B16, V1.B16, V1.B16
	VAND	V6.B16, V2.B16, V2.B16
	VAND	V7.B16, V3.B16, V3.B16
	VST1.P	[V0.B16, V1.B16, V2.B16, V3.B16], 64(R0)
	VCNT	V0.B16, V0.B16
	VCNT	V1.B16, V1.B16
	VCNT	V2.B16, V2.B16
	VCNT	V3.B16, V3.B16
	VADD	V1.B16, V0.B16, V0.B16
	VADD	V3.B16, V2.B16, V2.B16
	VADD	V2.B16, V0.B16, V0.B16
	VUADDW	V0.B8, V16.H8, V16.H8
	VUADDW2	V0.B16, V18.H8, V18.H8
	SUBS	$1, R5, R5
	BNE	andCardSliceNEON_loop
	VUADDW	V16.H4, V17.S4, V17.S4
	VUADDW2	V16.H8, V17.S4, V17.S4
	VUADDW	V18.H4, V17.S4, V17.S4
	VUADDW2	V18.H8, V17.S4, V17.S4
	VEOR	V16.B16, V16.B16, V16.B16
	VEOR	V18.B16, V18.B16, V18.B16
	CBNZ	R4, andCardSliceNEON_block
	VUADDLV	V17.S4, V0
	VMOV	V0.D[0], R7
	ADD	R7, R6, R6
andCardSliceNEON_tail:
	AND	$7, R3, R3
	CBZ	R3, andCardSliceNEON_end
andCardSliceNEON_tail_loop:
	VLD1.P	8(R1), [V0.D1]
	VLD1.P	8(R2), [V1.D1]
	VAND	V1.B16, V0.B16, V0.B16
	VST1.P	[V0.D1], 8(R0)
	VCNT	V0.B8, V0.B8
	VUADDLV	V0.B8, V0
	VMOV	V0.S[0], R7
	ADD	R7, R6, R6
	SUBS	$1, R3, R3
	BNE	andCardSliceNEON_tail_loop
andCardSliceNEON_end:
	MOVD	R6, ret+72(FP)
	RET

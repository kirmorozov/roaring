//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// NEON (Advanced SIMD) word-slice boolean kernels for bitmap containers, the
// arm64 counterpart of bitsetops_avx512_amd64.s. Each routine writes dst[i]
// = a[i] op b[i] over len(dst) words; dst may alias a or b because a whole
// group of source words is loaded into registers before any result is
// stored.
//
// NEON is mandatory in the ARMv8-A baseline that every arm64 CPU implements,
// so unlike the amd64 AVX-512 code there is no runtime feature check: these
// routines are always used on arm64 (see bitsetops_neon_arm64.go). The
// pure-Go versions in bitsetops.go stay in use on other architectures, under
// gccgo and on appengine, which compile bitsetops_generic_ops.go instead.
//
// Algorithm: the main loop consumes 8 words (64 bytes) per input stream with
// one post-indexed VLD1 load list per side, applies the boolean op
// register-wise, and writes the result back with one post-indexed VST1 store
// list, so eight words cost three memory instructions plus four ALU
// instructions. The kernel unrolled to 128 bytes per iteration measured the
// same, so the narrow loop is kept: it uses half the registers and less
// code. The remaining len(dst)%8 words go through a scalar loop; they never
// occur for a bitmap container, which is always 1024 words, and are too few
// to pay for a vector pass over them.
//
// Go's assembler has no VBIC, so AndNot uses BSL instead. Go spells BSL with
// the sources first and the destination last, and it is the old destination
// that selects: VBSL Vm, Vn, Vd leaves d holding m where its own bits are
// clear and n where they are set. With n the all-zero register, d holding b
// and m holding a, that is a where b is clear and zero where b is set, i.e.
// a &^ b.

// func orSliceNEON(dst, a, b []uint64)
// Or over a whole slice: dst[i] = a[i] | b[i] for every i in dst.
TEXT ·orSliceNEON(SB), NOSPLIT, $0-72
	MOVD	dst_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	dst_len+8(FP), R3
	LSR	$3, R3, R4
	CBZ	R4, orSliceNEON_tail
orSliceNEON_loop:
	VLD1.P	64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P	64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	VORR	V4.B16, V0.B16, V0.B16
	VORR	V5.B16, V1.B16, V1.B16
	VORR	V6.B16, V2.B16, V2.B16
	VORR	V7.B16, V3.B16, V3.B16
	VST1.P	[V0.B16, V1.B16, V2.B16, V3.B16], 64(R0)
	SUBS	$1, R4, R4
	BNE	orSliceNEON_loop
orSliceNEON_tail:
	AND	$7, R3, R3
	CBZ	R3, orSliceNEON_done
orSliceNEON_scalar:
	MOVD	(R1), R5
	MOVD	(R2), R6
	ORR	R6, R5, R5
	MOVD	R5, (R0)
	ADD	$8, R1, R1
	ADD	$8, R2, R2
	ADD	$8, R0, R0
	SUBS	$1, R3, R3
	BNE	orSliceNEON_scalar
orSliceNEON_done:
	RET

// func andSliceNEON(dst, a, b []uint64)
// And over a whole slice: dst[i] = a[i] & b[i] for every i in dst.
TEXT ·andSliceNEON(SB), NOSPLIT, $0-72
	MOVD	dst_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	dst_len+8(FP), R3
	LSR	$3, R3, R4
	CBZ	R4, andSliceNEON_tail
andSliceNEON_loop:
	VLD1.P	64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P	64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	VAND	V4.B16, V0.B16, V0.B16
	VAND	V5.B16, V1.B16, V1.B16
	VAND	V6.B16, V2.B16, V2.B16
	VAND	V7.B16, V3.B16, V3.B16
	VST1.P	[V0.B16, V1.B16, V2.B16, V3.B16], 64(R0)
	SUBS	$1, R4, R4
	BNE	andSliceNEON_loop
andSliceNEON_tail:
	AND	$7, R3, R3
	CBZ	R3, andSliceNEON_done
andSliceNEON_scalar:
	MOVD	(R1), R5
	MOVD	(R2), R6
	AND	R6, R5, R5
	MOVD	R5, (R0)
	ADD	$8, R1, R1
	ADD	$8, R2, R2
	ADD	$8, R0, R0
	SUBS	$1, R3, R3
	BNE	andSliceNEON_scalar
andSliceNEON_done:
	RET

// func xorSliceNEON(dst, a, b []uint64)
// Xor over a whole slice: dst[i] = a[i] ^ b[i] for every i in dst.
TEXT ·xorSliceNEON(SB), NOSPLIT, $0-72
	MOVD	dst_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	dst_len+8(FP), R3
	LSR	$3, R3, R4
	CBZ	R4, xorSliceNEON_tail
xorSliceNEON_loop:
	VLD1.P	64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P	64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	VEOR	V4.B16, V0.B16, V0.B16
	VEOR	V5.B16, V1.B16, V1.B16
	VEOR	V6.B16, V2.B16, V2.B16
	VEOR	V7.B16, V3.B16, V3.B16
	VST1.P	[V0.B16, V1.B16, V2.B16, V3.B16], 64(R0)
	SUBS	$1, R4, R4
	BNE	xorSliceNEON_loop
xorSliceNEON_tail:
	AND	$7, R3, R3
	CBZ	R3, xorSliceNEON_done
xorSliceNEON_scalar:
	MOVD	(R1), R5
	MOVD	(R2), R6
	EOR	R6, R5, R5
	MOVD	R5, (R0)
	ADD	$8, R1, R1
	ADD	$8, R2, R2
	ADD	$8, R0, R0
	SUBS	$1, R3, R3
	BNE	xorSliceNEON_scalar
xorSliceNEON_done:
	RET

// func andNotSliceNEON(dst, a, b []uint64)
// AndNot over a whole slice: dst[i] = a[i] &^ b[i] for every i in dst.
TEXT ·andNotSliceNEON(SB), NOSPLIT, $0-72
	MOVD	dst_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	dst_len+8(FP), R3
	VEOR	V28.B16, V28.B16, V28.B16
	LSR	$3, R3, R4
	CBZ	R4, andNotSliceNEON_tail
andNotSliceNEON_loop:
	VLD1.P	64(R1), [V0.B16, V1.B16, V2.B16, V3.B16]
	VLD1.P	64(R2), [V4.B16, V5.B16, V6.B16, V7.B16]
	VBSL	V0.B16, V28.B16, V4.B16
	VBSL	V1.B16, V28.B16, V5.B16
	VBSL	V2.B16, V28.B16, V6.B16
	VBSL	V3.B16, V28.B16, V7.B16
	VST1.P	[V4.B16, V5.B16, V6.B16, V7.B16], 64(R0)
	SUBS	$1, R4, R4
	BNE	andNotSliceNEON_loop
andNotSliceNEON_tail:
	AND	$7, R3, R3
	CBZ	R3, andNotSliceNEON_done
andNotSliceNEON_scalar:
	MOVD	(R1), R5
	MOVD	(R2), R6
	BIC	R6, R5, R5
	MOVD	R5, (R0)
	ADD	$8, R1, R1
	ADD	$8, R2, R2
	ADD	$8, R0, R0
	SUBS	$1, R3, R3
	BNE	andNotSliceNEON_scalar
andNotSliceNEON_done:
	RET

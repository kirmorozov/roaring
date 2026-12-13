//go:build arm64 && !gccgo && !appengine

#include "textflag.h"

// func fillArrayOpsVector(bitmap1 []uint64, bitmap2 []uint64, container []uint16, op int) bool
//
// Hand-written SVE (SVE1 only) kernel for fillArrayAND / fillArrayANDNOT /
// fillArrayXOR, the three bitmap-container decoders that combine two bitmaps
// word by word and write the positions of the set bits of the combined words
// into container. The Go loops in util.go already compile the combination
// itself to vectorized AND, AND NOT and XOR, but they enumerate the bit
// positions with bits.OnesCount64, which on arm64 has no POPCNT instruction
// and becomes a shift-and-add chain per emitted value. This kernel fuses the
// combination into the enumeration instead: each word is classified and its
// runs of set bits are written without any per-value population count.
//
// The kernel walks the inputs four words at a time:
//
//   - An OR-tree over the four combined words skips a whole group of empty
//     words with a handful of instructions, which is what a sparse container
//     spends most of its walk on.
//   - An AND-tree recognizes four words that are set end to end and writes
//     the 256 consecutive values with vector stores (this is where decoding
//     the intersection of two dense runs pays off).
//   - Any other word is walked one value at a time: the index of the lowest
//     set bit is the count of leading zeros of the reversed word, so no
//     shift chain and no population count is needed.
//
// The op argument picks the combining function and is loaded once. The
// kernel deliberately contains no calls: the Go assembler rewrites every RET
// into the function epilogue, so intra-function BL/RET "subroutines" are not
// possible.
//
// Registers:
//   R0  value being stored (leaf function, so the register is free)
//   R1  words remaining in the walk (counts down by four)
//   R2  cursor into bitmap1
//   R3  cursor into bitmap2
//   R4  base of the output slice
//   R5  output length in uint16 elements
//   R6  scratch (combined word, bounds scratch)
//   R7..R9, R11 the four combined words of the current group
//   R10 output write index (counts up)
//   R12 uint16 lanes per vector store (VL/2)
//   R13 the op selector (opsAnd, opsAndNot, opsXor from fillarray_ops_arm64.go)
//   R14 the all-ones word, for the full-word test
//   R15 value base of the current word (word index times 64)
//   Z3  0, 1, 2, ... in 16-bit lanes, for the vector stores
//   Z4  vector store data
//   P0  all-true pattern, for the vector add
//   P3  the first R12 lanes, for the vector stores
TEXT ·fillArrayOpsVector(SB), NOSPLIT, $0-81
	// Slice layout: base, len, cap, so a slice takes 24 bytes of the frame.
	MOVD bitmap1_base+0(FP), R2
	MOVD bitmap1_len+8(FP), R6
	MOVD bitmap2_base+24(FP), R3
	MOVD bitmap2_len+32(FP), R13
	MOVD container_base+48(FP), R4
	MOVD container_len+56(FP), R5

	// The callers pass whole containers, and a group needs all four words of
	// the last group; anything else the Go loop handles. The length is also
	// what the bounds checks below compare against, so the output stores
	// never need an index that could wrap.
	CBZ R6, fa_fail
	CMP R6, R13
	BNE fa_fail
	AND $3, R6, R1
	CBNZ R1, fa_fail
	MOVD R6, R1

	// An output longer than 32767 elements cannot be bounds checked against
	// the group writes below without extra care; those sizes do not occur at
	// the call sites, so hand them to the Go loop.
	CMP $32767, R5
	BGT fa_fail

	// One 16-bit lane per 2 bytes of vector length, at least one and at most
	// 16 lanes: the vector stores below place one chunk of lanes values.
	WORD $0x04bf502d // rdvl x13, #1
	LSR $1, R13, R12
	CBZ R12, fa_fail
	CMP $16, R12
	BGT fa_fail

	// Values are written as base plus the lane index, for the consecutive
	// runs of the vector stores.
	WORD $0x2558e3e0 // ptrue p0.h
	WORD $0x04614003 // index z3.h, #0, #1
	WORD $0x256c07e3 // whilelt p3.h, wzr, w12

	MOVD ZR, R10
	MOVD ZR, R15
	MOVD $-1, R14
	MOVD op+72(FP), R13

	// Four words at a time. The words are combined right where they are
	// loaded, so the walk never touches the combined bitmap again.
fa_words:
	// The op is compared once per group, and the group is then combined by
	// straight-line code: the three operations differ only in the one
	// instruction that combines a pair of words, and the classification and
	// the walk below read the combined words from the same four registers
	// whichever body wrote them.
	CMP $0, R13
	BEQ fa_combine_and
	CMP $1, R13
	BEQ fa_combine_bic
	B fa_combine_eor
fa_combine_and:
	MOVD (R2), R7
	MOVD (R3), R6
	AND R6, R7, R7
	MOVD 8(R2), R8
	MOVD 8(R3), R6
	AND R6, R8, R8
	MOVD 16(R2), R9
	MOVD 16(R3), R6
	AND R6, R9, R9
	MOVD 24(R2), R11
	MOVD 24(R3), R6
	AND R6, R11, R11
	B fa_classify
fa_combine_bic:
	MOVD (R2), R7
	MOVD (R3), R6
	BIC R6, R7, R7
	MOVD 8(R2), R8
	MOVD 8(R3), R6
	BIC R6, R8, R8
	MOVD 16(R2), R9
	MOVD 16(R3), R6
	BIC R6, R9, R9
	MOVD 24(R2), R11
	MOVD 24(R3), R6
	BIC R6, R11, R11
	B fa_classify
fa_combine_eor:
	MOVD (R2), R7
	MOVD (R3), R6
	EOR R6, R7, R7
	MOVD 8(R2), R8
	MOVD 8(R3), R6
	EOR R6, R8, R8
	MOVD 16(R2), R9
	MOVD 16(R3), R6
	EOR R6, R9, R9
	MOVD 24(R2), R11
	MOVD 24(R3), R6
	EOR R6, R11, R11
fa_classify:
	// Either the four words are all empty, or all full, or they have to be
	// looked at one by one.
	ORR R8, R7, R6
	ORR R9, R6, R6
	ORR R11, R6, R6
	CBZ R6, fa_empty4
	AND R8, R7, R6
	AND R9, R6, R6
	AND R11, R6, R6
	CMP R14, R6
	BNE fa_w0

	// All four words set end to end: 256 consecutive values, a chunk of lanes
	// of them to the vector store at a time, every lane active so that they
	// land side by side. A shared run is usually much longer than four words,
	// so this is where the intersection of two ranges is decoded.
	MOVD R15, R6
	ADD $256, R15, R9
fa_full4:
	ADD R12, R10, R8
	CMP R5, R8
	BHI fa_fail
	WORD $0x056038c4 // mov z4.h, w6
	WORD $0x04400064 // add z4.h, p0/m, z4.h, z3.h
	WORD $0xe4aa4c84 // st1h {z4.h}, p3, [x4, x10, lsl #1]
	ADD R12, R10, R10
	ADD R12, R6, R6
	CMP R9, R6
	BLO fa_full4
	// The stores left the value cursor at the word after the group; the
	// walks add the per-word steps themselves, so take it as is.
	MOVD R6, R15
	ADD $32, R2, R2
	ADD $32, R3, R3
	SUB $4, R1, R1
	CBZ R1, fa_done
	B fa_words

	// One value at a time: the index of the lowest set bit is the count of
	// leading zeros of the reversed word. The combined words stay in their
	// registers here, so nothing is recomputed between the group tests and
	// the enumeration.
fa_w0:
	CBZ R7, fa_w1
fa_b0:
	RBIT R7, R6
	CLZ R6, R6
	CMP R5, R10
	BHS fa_fail
	ADD R6, R15, R0
	MOVH R0, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R7, R6
	AND R6, R7, R7
	CBNZ R7, fa_b0
fa_w1:
	ADD $64, R15, R15
	CBZ R8, fa_w2
fa_b1:
	RBIT R8, R6
	CLZ R6, R6
	CMP R5, R10
	BHS fa_fail
	ADD R6, R15, R0
	MOVH R0, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R8, R6
	AND R6, R8, R8
	CBNZ R8, fa_b1
fa_w2:
	ADD $64, R15, R15
	CBZ R9, fa_w3
fa_b2:
	RBIT R9, R6
	CLZ R6, R6
	CMP R5, R10
	BHS fa_fail
	ADD R6, R15, R0
	MOVH R0, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R9, R6
	AND R6, R9, R9
	CBNZ R9, fa_b2
fa_w3:
	ADD $64, R15, R15
	CBZ R11, fa_advance
fa_b3:
	RBIT R11, R6
	CLZ R6, R6
	CMP R5, R10
	BHS fa_fail
	ADD R6, R15, R0
	MOVH R0, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R11, R6
	AND R6, R11, R11
	CBNZ R11, fa_b3
fa_advance:
	ADD $64, R15, R15
	ADD $32, R2, R2
	ADD $32, R3, R3
	SUB $4, R1, R1
	CBZ R1, fa_done
	B fa_words

fa_empty4:
	ADD $256, R15, R15
	ADD $32, R2, R2
	ADD $32, R3, R3
	SUB $4, R1, R1
	CBZ R1, fa_done
	B fa_words

fa_done:
	MOVD $1, R1
	MOVB R1, ret+80(FP)
	RET


fa_fail:
	MOVD ZR, R1
	MOVB R1, ret+80(FP)
	RET

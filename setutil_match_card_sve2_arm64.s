//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// Block-wise all-pairs intersection with SVE2 MATCH, for the cardinality of an
// intersection of two sorted uint16 sets.
//
// MATCH compares every element of a vector against every element of the same
// 128-bit segment of another vector and writes the result to a predicate: for
// halfwords it answers the 8x8 "does this value occur anywhere in the other
// block" question in one instruction, which makes it the SVE equivalent of
// x86 PCMPISTRM with EQUAL_ANY semantics. That is what CRoaring uses SSE4.2
// for, and the kernel here follows the same scheme: compare two blocks of 8
// elements, one from each sorted set, then advance the block whose maximum is
// smaller.
//
// Why that is correct: both sets are sorted and free of duplicates, the
// invariant arrayContainer keeps for its content. Two equal elements can only
// go uncounted if the block holding one of them were advanced past while the
// block holding the other had not. The advance moves only the block with the
// smaller maximum, and any element of the other set that could still equal an
// element of that block is <= that maximum, so it sits in the block that stays
// put: the pair is always compared together, and never twice.
//
// Only the first 128 bits of the vectors are used: the predicate that governs
// the loads and the compare is built with "whilelt ... 8", so the kernel gives
// the same result at VL=128 (DGX Spark, Graviton 4/5) and at VL=256 (a wider
// SVE2 core, where MATCH would not compare across a segment boundary anyway).
// Nothing here assumes a vector length. The kernel checks the hasSVE2 tier and
// the block length itself and reports a refusal with negative indices, so the
// caller can call it directly and hand the whole pair to the pure-Go merge
// whenever those checks fail.
//
// Go 1.24's arm64 assembler has no SVE mnemonics, so the SVE instructions are
// WORDs with the real instruction as their comment; everything the assembler
// does know is written normally. Like the NEON code in setutil_arm64.s, these
// kernels use caller-saved registers only (R0 through R15) and leave
// R16 through R30, the link, frame and goroutine registers, alone.

// func sve2IntersectCard(set1, set2 []uint16) (count, i, j int)
//
// Counts the elements the two sets have in common, stopping as soon as one set
// has fewer than sve2Block elements left; i and j are the indices it stopped
// at, so the caller can merge the rest. Both the tier and the block length are
// checked here: a negative index tells the caller to merge the whole pair in
// Go, which is what lets the caller call this directly instead of through a
// wrapper that would only check the tier.
TEXT ·sve2IntersectCard(SB), NOSPLIT, $0-72
	MOVBU	·hasSVE2(SB), R9
	CBZ	R9, empty				// no SVE2: the caller takes the whole pair in Go
	MOVD	set1+0(FP), R0			// read cursor in set1
	MOVD	set2+24(FP), R1			// read cursor in set2
	MOVD	R0, R14				// bases, to turn the cursors back into indices
	MOVD	R1, R15
	MOVD	set1_len+8(FP), R2
	MOVD	set2_len+32(FP), R3
	CMP	$8, R2
	BLT	empty
	CMP	$8, R3
	BLT	empty
	ADD	R2<<1, R0, R12			// last block start = end of the set, minus 8 elements
	SUB	$16, R12, R12
	ADD	R3<<1, R1, R13
	SUB	$16, R13, R13
	MOVD	ZR, R4				// shared elements counted so far
	MOVD	ZR, R7				// constant zero
	MOVD	$8, R8				// lanes in one MATCH block
	MOVD	$16, R3				// one whole block, in bytes (R3 held a length until here)
	WORD	$0x256817e0			// whilelt p0.h, xzr, x8: govern the loads and the compare with the first 8 lanes

loop:
	CMP	R12, R0				// both blocks must be full 8
	BGT	done
	CMP	R13, R1
	BGT	done
	WORD	$0xa4a0a000			// ld1h {z0.h}, p0/z, [x0]
	WORD	$0xa4a0a021			// ld1h {z1.h}, p0/z, [x1]
	WORD	$0x45618001			// match p1.h, p0/z, z0.h, z1.h: which elements of block 1 occur in block 2
	WORD	$0x25608429			// cntp x9, p1, p1.h
	ADD	R9, R4, R4
	MOVHU	14(R0), R5			// the maximum of a sorted block is its last element
	MOVHU	14(R1), R6
	CMP	R6, R5				// max1 - max2; SVE instructions and ADD do not touch the flags
	CSEL	LE, R3, R7, R10			// advance the block with the smaller maximum,
	CSEL	LE, R7, R3, R11			// and only that one: 16 bytes, or nothing
	ADD	R10, R0, R0
	ADD	R11, R1, R1
	B	loop

done:
	MOVD	R4, count+48(FP)
	SUB	R14, R0, R9
	LSR	$1, R9, R9
	MOVD	R9, i+56(FP)
	SUB	R15, R1, R9
	LSR	$1, R9, R9
	MOVD	R9, j+64(FP)
	RET

empty:
	// Nothing was counted and nothing was walked: the negative indices are how
	// the kernel says "the Go merge takes the whole pair".
	MOVD	ZR, count+48(FP)
	MOVD	$-1, R10
	MOVD	R10, i+56(FP)
	MOVD	R10, j+64(FP)
	RET

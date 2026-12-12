//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// Block-wise set difference (set1 without set2) with SVE2 MATCH, for the array
// containers' sorted uint16 content.
//
// The scheme is the one CRoaring uses SSE4.2 PCMPISTRM for: compare 8 elements
// of each sorted set at a time — NMATCH answers, for every element of the block
// of set1, whether it is absent from the block of set2 — and advance the block
// whose maximum is smaller, both blocks on a tie.
//
// The one thing that makes a difference harder than an intersection is that an
// element of set1 has to be stored exactly once, while its block is compared
// against every block of set2 that overlaps it. So the kernel keeps a
// predicate, p2, of "not found in any block compared so far": NMATCH against
// the current block is ANDed into it, and the block of set1 is stored only when
// its own maximum is the smaller one, i.e. when it is known that no later block
// of set2 can contain the element either. Reset when the block of set1 moves on.
//
// Why that is correct: both sets are sorted and free of duplicates, the
// invariant arrayContainer keeps for its content. When a block of set1 is
// stored, its maximum is <= the maximum of the live block of set2, so every
// element of set2 that is <= that maximum has been inside a block compared
// against it, and every later block holds larger values only: what is left
// unmatched now is unmatched for good. Blocks of set2 dropped earlier cannot
// matter either — a block of set2 is dropped only while a block of set1 with a
// larger maximum is live, so its elements are smaller than everything the
// current block of set1 can hold. That last statement is also the contract the
// tail is handed: the merge may start at set2[j] with set1[i], because every
// element before set2[j] is smaller than every element of set1 from i on. j is
// where set2 had got to when the last block of set1 was decided, not where the
// live block of set2 is now, for exactly that reason.
//
// Storing the survivors of a block is the part SVE does not hand you. A
// predicated ST1H is positional, not compacting: it leaves a hole where a lane
// was inactive, and COMPACT has no halfword form. So the kernel permutes
// instead, the way the x86 code does with a PSHUFB table: UADDV of 1<<lane over
// the survivors gives an 8-bit mask, the mask indexes a table of lane orders
// (see sve2DiffShuffle), and TBL gathers the survivors to the front of a
// register, where a whole-block store can write them. Two cases skip all of
// that: no survivor stores nothing, eight survivors are already in place.
//
// Only the first 128 bits of the vectors are used: the predicate that governs
// the loads, the compare and the store is built with "whilelt ... 8", so the
// kernel gives the same result at VL=128 and at VL=256 and nothing here assumes
// a vector length. The lanes above eight never matter: the table lookup reads
// them as zero, and the store stops at eight. The kernel checks the hasSVE2
// tier and the block length itself and reports a refusal with negative indices,
// so the caller can call it directly and hand the whole pair to the pure-Go
// merge whenever those checks fail — and also when the walk decided no block at
// all, which would otherwise be merged a second time for nothing.
//
// Writes never pass the read cursor: a block store covers 16 bytes at the write
// cursor, and the write cursor never gets ahead of the read cursor, so the
// furthest byte it can touch is the end of the block already in registers. That
// is what makes the in-place use in iandNotArray, where buffer is set1 itself,
// safe.
//
// Go 1.24's arm64 assembler has no SVE mnemonics, so the SVE instructions are
// WORDs with the real instruction as their comment; everything the assembler
// does know is written normally. Like the NEON code in setutil_arm64.s, the
// kernel uses caller-saved registers only (R0 through R15) and leaves R16
// through R30, the link, frame and goroutine registers, alone.

// func sve2Difference(set1, set2 []uint16, buffer []uint16) (pos, i, j int)
//
// pos is how many elements were written to buffer, i and j the indices the
// caller merges the rest from.
TEXT ·sve2Difference(SB), NOSPLIT, $0-96
	MOVBU	·hasSVE2(SB), R9
	CBZ	R9, refuse			// no SVE2: the caller merges the whole pair in Go
	MOVD	set1+0(FP), R0			// read cursor in set1
	MOVD	set2+24(FP), R1			// read cursor in set2
	MOVD	buffer+48(FP), R4			// write cursor in buffer
	MOVD	set1_len+8(FP), R5
	MOVD	set2_len+32(FP), R3
	MOVD	R0, R14				// bases, to turn the cursors back into indices
	MOVD	R1, R15
	MOVD	R1, R2				// where the live block of set1 began: the tail's set2
	CMP	$8, R5
	BLT	refuse
	CMP	$8, R3
	BLT	refuse
	ADD	R5<<1, R0, R12			// last block start = end of the set, minus 8 elements
	SUB	$16, R12, R12
	ADD	R3<<1, R1, R13
	SUB	$16, R13, R13
	MOVD	ZR, R7				// elements written so far
	MOVD	$8, R8				// lanes in one MATCH block
	MOVD	$16, R11				// one whole block, in bytes
	MOVD	$·sve2DiffPow(SB), R10
	WORD	$0x256817e0			// whilelt p0.h, xzr, x8: govern the loads, the compare and the store with the first 8 lanes
	WORD	$0x256817e2			// whilelt p2.h, xzr, x8: nothing of this block found yet
	WORD	$0x2518e3e3			// ptrue p3.b: reduce over every lane
	WORD	$0xa4a0a146			// ld1h {z6.h}, p0/z, [x10]: 1<<lane, for turning a survivor predicate into a mask
	MOVD	$·sve2DiffShuffle(SB), R10	// lane orders, 16 bytes per mask
	WORD	$0x2578c008			// mov z8.h, #0: the other half of that select. Not z7: the reduction below writes that register.

loop:
	CMP	R12, R0				// both blocks must be full 8
	BGT	done
	CMP	R13, R1
	BGT	done
	WORD	$0xa4a0a000			// ld1h {z0.h}, p0/z, [x0]
	WORD	$0xa4a0a021			// ld1h {z1.h}, p0/z, [x1]
	WORD	$0x45618011			// nmatch p1.h, p0/z, z0.h, z1.h: which elements of block 1 are absent from block 2
	WORD	$0x25024022			// and p2.b, p0/z, p1.b, p2.b: ... and absent from every block compared so far
	MOVHU	14(R0), R5			// the maximum of a sorted block is its last element
	MOVHU	14(R1), R3
	CMP	R3, R5				// max1 - max2; the SVE instructions do not touch the flags
	CSEL	EQ, R11, ZR, R6			// a tie retires the block of set2 as well
	BGT	advance2
	WORD	$0x25608049			// cntp x9, p0, p2.h: how many of block 1 survive
	CBZ	R9, advance1			// none of them do
	CMP	$8, R9
	BNE	mixed
	WORD	$0xe4a0e080			// st1h {z0.h}, p0, [x4]: all of them do, they are already in place
	ADD	$16, R4, R4
	ADD	$8, R7, R7
	B	advance1

mixed:
	WORD	$0x0568c8c3			// sel z3.h, p2, z6.h, z8.h: 1<<lane for each survivor
	WORD	$0x04412c69			// uaddv d9, p3, z3.h: the survivors' bits, summed
	WORD	$0x9e660123			// fmov x3, d9: ... and out to a general register, to index the table
	ADD	R3<<4, R10, R3			// its row of sixteen lane orders
	WORD	$0xa4a0a064			// ld1h {z4.h}, p0/z, [x3]
	WORD	$0x05643005			// tbl z5.h, {z0.h}, z4.h: the survivors, packed to the front
	WORD	$0xe4a0e085			// st1h {z5.h}, p0, [x4]: whole block, the tail of it is overwritten later
	ADD	R9<<1, R4, R4
	ADD	R9, R7, R7

advance1:
	ADD	$16, R0, R0			// on to the next block of set1
	WORD	$0x256817e2			// whilelt p2.h, xzr, x8: fresh accumulator for it
	ADD	R6, R1, R1
	MOVD	R1, R2				// ... and a new lower bound for the tail's set2
	B	loop

advance2:
	ADD	$16, R1, R1			// max2 < max1: block 2 holds nothing the next block can match
	B	loop

done:
	CMP	R14, R0				// nothing stored means nothing decided
	BEQ	refuse				// (the walk compared blocks of set2 against a block of
						// set1 it never got to write): handing that to the merge as a
						// "tail" would just do the same work twice, so refuse and
						// let the caller merge the whole pair.
	MOVD	R7, pos+72(FP)
	SUB	R14, R0, R9
	LSR	$1, R9, R9
	MOVD	R9, i+80(FP)
	SUB	R15, R2, R9			// set2 from where the live block of set1 began
	LSR	$1, R9, R9
	MOVD	R9, j+88(FP)
	RET

refuse:
	// Nothing written and nothing walked: the negative indices are how the
	// kernel says "the Go merge takes the whole pair".
	MOVD	ZR, pos+72(FP)
	MOVD	$-1, R9
	MOVD	R9, i+80(FP)
	MOVD	R9, j+88(FP)
	RET

//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// Block-wise symmetric difference with SVE2 MATCH, for the array containers'
// sorted uint16 content.
//
// The shape is the one the difference kernel has — compare 8 elements of each
// sorted set at a time and advance a block when nothing left of the other set
// can still match it — with one difference that decides the whole design: here
// BOTH sets contribute elements to the output, so a block may only be written
// when everything that sorts before it has been written too.
//
// That rules out the obvious shortcut. Writing each block's survivors as soon
// as they are known is what the difference kernel does, and it works there
// because only one set is ever output; with two sets it loses the order, since
// a block can stay resident (its maximum is the larger one) while holding
// elements smaller than the blocks retired in the meantime. So this kernel
// writes only in the two cases where the value order is settled by the ranges
// the two blocks cover, and stops when it is not:
//
//   max(block 1) < min(block 2)  write all of block 1, move on in set 1
//   max(block 2) < min(block 1)  write all of block 2, move on in set 2
//   the two blocks hold the same eight values   write nothing, move on in both
//   otherwise                    stop and hand the rest of the pair to the merge
//
// Why those are the safe ones. A block is below every value still to be read
// from the other set exactly when its maximum is under that set's next block's
// minimum: the other set is sorted, so everything after that minimum is larger
// still, and nothing it holds can cancel an element of the block or be cancelled
// by one. Nothing already retired was ever equal to one of its elements either:
// a retired block of the other set was either written, and then the invariant
// below puts it strictly lower, or retired as identical to a resident block, and
// then its values are that block's values, which are lower than this block's
// because the resident block has since moved on. So every element of the block is
// in the answer, none of the blocks read later is, and writing the block whole
// — with no lane dropped, no permute, no predicate beyond the eight — is exactly
// the next run of the output.
//
// Why the third case needs only one compare. Both blocks hold eight distinct
// values, so if all eight of block 1's values appear in block 2 the two blocks
// hold the same eight values: nothing in either is in the answer, and both
// advance. The converse — block 2 inside block 1 without the reverse — cannot
// happen at equal size, which is why one MATCH and one CNTP settle it.
//
// Why the output stays sorted. Each case writes a block whose every value is
// below every value that remains unread in either set: below the next block of
// the other set by the case's own condition, and below the rest of its own set
// because a set is sorted. So the written values increase without bound being
// revisited, and what is left when the walk stops is exactly the suffix of the
// answer: the merge can be handed (set1[i:], set2[j:]) and append to what was
// written.
//
// Where it stops, it stops honestly. When the two blocks interleave and neither
// covers the other, each has an element the other does not, so each has an
// element that must be output and neither can be written without losing the
// order — and no advance is possible at all, so the walk ends there rather than
// spending steps on a pair it cannot decide. It reports the cursors it reached,
// and reports negative indices when it retired no block at all, which is what
// tells the caller to merge the whole pair instead of a tail.
//
// Only the first 128 bits of the vectors are used: the predicate that governs
// the loads, the compare and the store is built with "whilelt ... 8", so the
// kernel behaves the same at VL=128 and VL=256. It checks the hasSVE2 tier and
// the block length itself, so the caller can call it directly and hand the whole
// pair to the pure-Go merge when those checks fail.
//
// Go 1.24's arm64 assembler has no SVE mnemonics, so the SVE instructions are
// WORDs with the real instruction as their comment; everything the assembler
// does know is written normally. Like the NEON code in setutil_arm64.s, the
// kernel uses caller-saved registers only and leaves R18 through R30, which Go
// keeps for the goroutine pointer, the link and the frame pointer, alone.

// func sve2ExclusiveUnion(set1, set2 []uint16, buffer []uint16) (pos, i, j int)
//
// pos is how many elements were written to buffer, i and j the indices the
// caller merges the rest from. The buffer belongs to the caller and has room for
// both sets: xorArray hands over a fresh container's content, whose capacity is
// |set1| + |set2|, and the kernel never writes more elements than the blocks it
// has consumed.
TEXT ·sve2ExclusiveUnion(SB), NOSPLIT, $0-96
	MOVBU	·hasSVE2(SB), R9
	CBZ	R9, refuse			// no SVE2: the caller merges the whole pair in Go
	MOVD	set1+0(FP), R0			// read cursor in set1
	MOVD	set2+24(FP), R1			// read cursor in set2
	MOVD	buffer+48(FP), R4			// write cursor in buffer
	MOVD	set1_len+8(FP), R3
	MOVD	set2_len+32(FP), R5
	MOVD	R0, R14				// bases, to turn the cursors back into indices
	MOVD	R1, R15
	CMP	$8, R3
	BLT	refuse
	CMP	$8, R5
	BLT	refuse
	ADD	R3<<1, R0, R12			// last block start = end of the set, minus 8 elements
	SUB	$16, R12, R12
	ADD	R5<<1, R1, R13
	SUB	$16, R13, R13
	MOVD	ZR, R7				// elements written so far
	MOVD	$8, R8				// lanes in one MATCH block
	MOVD	$16, R11				// one whole block, in bytes
	WORD	$0x256817e0			// whilelt p0.h, xzr, x8: the first 8 lanes govern loads, compare and store

loop:
	CMP	R12, R0				// both blocks must be full 8
	BGT	done
	CMP	R13, R1
	BGT	done
	MOVHU	0(R0), R5				// the four bounds decide which block, if either,
	MOVHU	14(R0), R6			// can be retired: the block that is wholly below
	MOVHU	0(R1), R9			// the other's next value is wholly below everything
	MOVHU	14(R1), R10			// the other set has left
	CMP	R9, R6
	BLO	store_left			// max1 < min2
	CMP	R5, R10
	BLO	store_right			// max2 < min1
	WORD	$0xa4a0a000			// ld1h {z0.h}, p0/z, [x0]
	WORD	$0xa4a0a021			// ld1h {z1.h}, p0/z, [x1]
	WORD	$0x45618001			// match p1.h, p0/z, z0.h, z1.h: which elements of block 1 are in block 2
	WORD	$0x25608029			// cntp x9, p0, p1.h
	CMP	$8, R9
	BNE	done				// each block holds something the other does not:
	ADD	R11, R0, R0				// nothing can be decided, so the merge takes the pair.
	ADD	R11, R1, R1				// All eight matched: the blocks hold the same values,
	B	loop					// so none of them is in the answer and both move on

store_left:
	WORD	$0xa4a0a000			// ld1h {z0.h}, p0/z, [x0]
	WORD	$0xe4a0e080			// st1h {z0.h}, p0, [x4]: the whole block is in the answer
	ADD	$16, R4, R4
	ADD	$8, R7, R7
	ADD	R11, R0, R0
	B	loop

store_right:
	WORD	$0xa4a0a021			// ld1h {z1.h}, p0/z, [x1]
	WORD	$0xe4a0e081			// st1h {z1.h}, p0, [x4]
	ADD	$16, R4, R4
	ADD	$8, R7, R7
	ADD	R11, R1, R1
	B	loop

done:
	CMP	R14, R0				// no block retired: the caller merges the whole pair,
	BNE	report				// rather than a tail it has already walked
	CMP	R15, R1
	BNE	report
	B	refuse

report:
	MOVD	R7, pos+72(FP)
	SUB	R14, R0, R9
	LSR	$1, R9, R9
	MOVD	R9, i+80(FP)
	SUB	R15, R1, R9
	LSR	$1, R9, R9
	MOVD	R9, j+88(FP)
	RET

refuse:
	MOVD	ZR, pos+72(FP)
	MOVD	$-1, R9
	MOVD	R9, i+80(FP)
	MOVD	R9, j+88(FP)
	RET

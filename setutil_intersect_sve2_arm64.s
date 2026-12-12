//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// Block-wise intersection with SVE2 MATCH, for the array containers' sorted
// uint16 content.
//
// The scheme is the one CRoaring uses SSE4.2 PCMPISTRM for: compare 8 elements
// of each sorted set at a time — MATCH answers, for every element of the block
// of set1, whether the block of set2 holds it — and advance the block whose
// maximum is smaller, both blocks on a tie.
//
// What an intersection has to get right, and a difference does not, is that a
// common element is written exactly once. It is written on the step that finds
// it, which is the only step where both the block holding it in set1 and the
// block holding it in set2 are in registers at the same time. The compare and
// the store therefore run on every step, before either block is retired: a pair
// of resident blocks that was compared has had its matches written, and each
// pair of blocks is resident together at most one step, so nothing is written
// twice and nothing is skipped because the wrong block happened to be retired.
//
// Why nothing is lost: both sets are sorted and free of duplicates, the
// invariant arrayContainer keeps for its content. Two equal elements are no
// larger than the maximum of either of their blocks, so retiring the block with
// the smaller maximum cannot part a pair that has not been compared yet: the
// other block holds that element and everything up to its own larger maximum,
// including everything the retired block can still match. A block dropped
// earlier cannot matter either — a block is dropped only while a block of the
// other set with a larger maximum is resident, so its elements are smaller than
// everything that block can still hold. That is also the contract the tail is
// handed: the merge may start at set1[i] together with set2[j], the blocks the
// walk left resident, because every element before those two has been compared
// against every block it could have matched. Revisiting a resident block is
// harmless: its matches were written and its elements are smaller than the
// elements the tail starts at, so the merge cannot find them a second time.
//
// Why the output is sorted: a block is retired only when its maximum is the
// smaller of the two, so blocks of set1 are retired, and with them their
// matches, in increasing order of their values.
//
// Storing the matches of a block is the part SVE does not hand you. A predicated
// ST1H is positional, not compacting: it leaves a hole where a lane was
// inactive, and COMPACT has no halfword form. So the kernel permutes instead,
// the way the x86 code does with a PSHUFB table: UADDV of 1<<lane over the
// matched lanes gives an 8-bit mask, the mask indexes a table of lane orders
// (see sve2IntersectShuffle), and TBL gathers the matches to the front of a
// register. Two cases skip all of that: no match stores nothing, and a full
// block is already in place and is stored whole. Unlike the difference kernel
// the partial store is masked to the lanes written, because the caller's buffer
// here is only as large as the intersection can grow, min(|set1|,|set2|), and a
// whole block of lanes would be room the caller may not have promised. Writing
// that far is also impossible: every element written is drawn from a block of
// set1 already compared, and the blocks compared so far end with the one in
// registers, so the write cursor never passes the end of that block — which is
// what makes the in-place use in iandArray, where buffer is set1 itself, safe —
// and the same count is bounded by the blocks of set2 compared so far, so it
// never passes min(|set1|,|set2|), the room andArray promises.
//
// Only the first 128 bits of the vectors are used: the predicate that governs
// the loads and the compare is built with "whilelt ... 8", so the kernel gives
// the same result at VL=128 and at VL=256 and nothing here assumes a vector
// length. The lanes above eight never matter: the table lookup reads them as
// zero, and the store stops at eight. The kernel checks the hasSVE2 tier and
// the block length itself and reports a refusal with negative indices, so the
// caller can call it directly and hand the whole pair to the pure-Go merge
// whenever those checks fail — and also when the walk matched no block at all,
// which would otherwise be merged a second time for nothing. It refuses for the
// same reason after sixteen steps without a store, because two sets that share
// little are cheaper to merge than to walk: the rule bounds what a pair with
// nothing in common can cost the kernel to sixteen blocks instead of the whole
// pair, and a pair that does intersect normally stores from its first blocks, so
// the rule only fires where the walk was going to be thrown away anyway. Once it
// has written something it stops at the cursors instead of refusing, so the rule
// never costs a prefix already found.
//
// Go 1.24's arm64 assembler has no SVE mnemonics, so the SVE instructions are
// WORDs with the real instruction as their comment; everything the assembler
// does know is written normally. Like the NEON code in setutil_arm64.s, the
// kernel uses caller-saved registers only (R0 through R17, the last two being
// the assembler's temporaries) and leaves R18 through R30, which Go keeps for
// the goroutine pointer, the link and the frame pointer, alone.

// func sve2Intersect(set1, set2 []uint16, buffer []uint16) (pos, i, j int)
//
// pos is how many elements were written to buffer, i and j the indices the
// caller merges the rest from.
TEXT ·sve2Intersect(SB), NOSPLIT, $0-96
	MOVBU	·hasSVE2(SB), R9
	CBZ	R9, refuse			// no SVE2: the caller merges the whole pair in Go
	MOVD	set1+0(FP), R0			// read cursor in set1
	MOVD	set2+24(FP), R1			// read cursor in set2
	MOVD	buffer+48(FP), R4			// write cursor in buffer
	MOVD	set1_len+8(FP), R5
	MOVD	set2_len+32(FP), R3
	MOVD	R0, R14				// bases, to turn the cursors back into indices
	MOVD	R1, R15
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
	MOVD	$·sve2IntersectPow(SB), R10
	WORD	$0x256817e0			// whilelt p0.h, xzr, x8: govern the loads and the compare with the first 8 lanes
	WORD	$0x2518e3e3			// ptrue p3.b: reduce over every lane
	WORD	$0xa4a0a146			// ld1h {z6.h}, p0/z, [x10]: 1<<lane, for turning a match predicate into a mask
	MOVD	$·sve2IntersectShuffle(SB), R10	// lane orders, 16 bytes per mask
	WORD	$0x2578c008			// mov z8.h, #0: the other half of that select. Not z7: the reduction below writes that register.
	MOVD	$16, R8				// the streak counter, once the whilelt above has read the lane count

loop:
	CMP	R12, R0				// both blocks must be full 8
	BGT	done
	CMP	R13, R1
	BGT	done
	WORD	$0xa4a0a000			// ld1h {z0.h}, p0/z, [x0]
	WORD	$0xa4a0a021			// ld1h {z1.h}, p0/z, [x1]
	WORD	$0x45618001			// match p1.h, p0/z, z0.h, z1.h: which elements of block 1 are in block 2
	WORD	$0x25608029			// cntp x9, p0, p1.h: how many of block 1 are in block 2
	MOVHU	14(R0), R5			// the maximum of a sorted block is its last element, read
	MOVHU	14(R1), R6			// before the store: an in-place store may rewrite this block
	CMP	R6, R5				// max1 - max2; the SVE instructions do not touch the flags
	CSEL	LE, R11, ZR, R16		// the block with the smaller maximum is the one that moves on,
	CSEL	GE, R11, ZR, R17		// and on a tie both of them do
	CBZ	R9, nomatch			// nothing in common: nothing to write, but a block is retired
	CMP	$8, R9
	BNE	mixed
	WORD	$0xe4a0e080			// st1h {z0.h}, p0, [x4]: all of them are, they are already in place
	ADD	$16, R4, R4
	ADD	$8, R7, R7
	MOVD	$16, R8				// a store: the walk is paying for itself, so start the streak again
	B	next

mixed:
	WORD	$0x0568c4c3			// sel z3.h, p1, z6.h, z8.h: 1<<lane for each match
	WORD	$0x04412c69			// uaddv d9, p3, z3.h: the matches' bits, summed
	WORD	$0x9e660123			// fmov x3, d9: ... and out to a general register, to index the table
	ADD	R3<<4, R10, R3			// its row of sixteen lane orders
	WORD	$0xa4a0a064			// ld1h {z4.h}, p0/z, [x3]
	WORD	$0x05643005			// tbl z5.h, {z0.h}, z4.h: the matches, packed to the front
	WORD	$0x256917e4			// whilelt p4.h, xzr, x9: the store covers the lanes written, not the block
	WORD	$0xe4a0f085			// st1h {z5.h}, p4, [x4]
	ADD	R9<<1, R4, R4
	ADD	R9, R7, R7
	MOVD	$16, R8				// ... and here as well
	B	next

nomatch:
	SUB	$1, R8, R8				// a step that decided nothing: the walk cannot spend
	CBZ	R8, giveup				// too many of them without a store to show for it
	B	next

giveup:
	CBZ	R7, refuse				// with nothing written yet, the Go merge is the cheaper way
	B	done					// otherwise stop here: what is written stays written,
							// and the caller merges the rest

next:
	ADD	R16, R0, R0			// on to the next block of set1, if its maximum was the smaller
	ADD	R17, R1, R1			// ... and likewise for set2
	B	loop

done:
	CMP	ZR, R7				// nothing written means nothing decided
	BEQ	refuse				// (the walk compared blocks against a block of set1 it
						// never got to write): handing that to the merge as a "tail"
						// would just do the same work twice, so refuse and let the
						// caller merge the whole pair.
	MOVD	R7, pos+72(FP)
	SUB	R14, R0, R9
	LSR	$1, R9, R9
	MOVD	R9, i+80(FP)
	SUB	R15, R1, R9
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

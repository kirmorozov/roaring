//go:build arm64 && !gccgo && !appengine
// +build arm64,!gccgo,!appengine

#include "textflag.h"

// Decoding a bitmap container into a uint16 array container, for arm64 with SVE.
//
// The amd64 original (fillarray_vbmi2_amd64.s) turns a whole 64-bit word into
// its set-bit positions with one VPCOMPRESSB. SVE1 has nothing equivalent:
// COMPACT covers .s and .d only (the .b and .h forms arrived with SVE2's
// QCOMPACT), and ST1H is a predicated store, not a compacting one: an active
// lane goes to base + lane * 2, so a sparse predicate leaves gaps rather than
// closing them up. What SVE does give is a cheap way to emit a *full* chunk:
// with every lane of the chunk active, the predicated store writes chunkBits
// consecutive values, and the values themselves are just base + lane.
//
// Which of two things a container mostly consists of, empty words or full runs,
// decides what it costs, and the two want opposite treatments, so the kernel
// picks its strategy from the length of the destination, which is the
// container's cardinality:
//
//   - up to half the values set, the bitmap is walked four words at a time.
//     Four empty words are skipped together, since a sparse container spends
//     most of its time on empty words and the loop the Go code compiles to
//     costs a load, a compare and a branch for every one of them whether or not
//     it is empty. Four full words are stored by the vector unit, which is what
//     a container holding a long run of values pays for. Anything else has its
//     words emitted one at a time with RBIT+CLZ;
//   - above that, each word is walked in chunks of as many bits as there are
//     16-bit lanes (8 at VL=128, 16 at VL=256): an empty chunk is jumped over
//     in one go, a full one is a vector store, a partial one is scalar.
//
// Measured on a DGX Spark (Cortex-X925, VL=128) against the Go loop: 3.6x on a
// sparse container, 1.5x to 1.9x in the middle, 1.9x to 2.5x above half full,
// and 15x or more for a container that is entirely set, where every word takes
// the vector store.
//
// The kernel checks before each store that the values fit in the destination.
// If they do not, it returns false having stored nothing past the destination,
// and the caller falls back to the bounds-checked scalar loop, which panics at
// the slice bound. The destination is normally sized from the cardinality, but
// a bitmap that was not validated, or a caller-supplied slice that is too
// short, must not turn into out-of-bounds writes. Checking once per word rather
// than once per value measured the same, so the per value check, which is
// harder to get wrong, is used.
//
// The chunk size, the lane index vector and the chunk bound predicate all
// derive from RDVL, so the same code is correct at VL=128 (DGX Spark,
// Graviton 4) and VL=256 (Graviton 3). A chunk is never wider than 16 bits,
// because a .h lane can only test bit i mod 16, which also keeps the chunk
// predicate fully active at every vector length we run on; a wider register
// would make it partial, and is handed back to the scalar loop (see fa_wide)
// rather than relying on the store closing the gaps. Nothing here needs more
// than SVE1.
//
// Register use, shared by both strategies: R2 bitmap, R3 words left, R4
// destination base, R5 destination length in elements, R10 write offset in
// elements, R15 base value of the current word, R12 the chunk size in bits, R1
// the return value. R7 is a word being emitted, R8 its lowest set bit index and
// then the value, R9 the word with that bit removed, and in the word strategy
// R6 and R13 the two trees of ORs and ANDs that classify a group of four words,
// while R11 holds a fourth word of the group; in the chunked strategy R6 is the
// base value of the current chunk, R11 the chunk mask, R13 minus the chunk size
// (which rounds a bit index down to a chunk boundary) and R14 all ones, spare
// otherwise. Vector registers: p0 all lanes, p3 the lanes of a chunk, z3 the
// lane index, z4 the values.
//
// The SVE instructions are WORDs because Go's arm64 assembler knows no SVE
// mnemonics; the encodings were produced with GNU as on the target and checked
// against two disassemblers. Note that Go names the source before the
// destination, so RBIT R7, R8 is rbit x8, x7.

// func fillArrayVector(bitmap []uint64, container []uint16) bool
//
// Writes the values of the bitmap to container, which must be long enough for
// them; returns false, without writing past container, when it is not.
TEXT ·fillArrayVector(SB), NOSPLIT, $0-49
	MOVD bitmap_base+0(FP), R2
	MOVD bitmap_len+8(FP), R3
	MOVD container_base+24(FP), R4
	MOVD container_len+32(FP), R5
	CBZ R3, fa_done
	// Chunk size in bits: the number of 16-bit lanes. Above 16 a .h lane could
	// not test every bit of a chunk, and the predicated store would have to
	// close gaps, which it does not do.
	WORD $0x04bf502d // rdvl x13, #1
	LSR $1, R13, R12
	CBZ R12, fa_wide // no lanes to walk with, so hand it back
	CMP $16, R12
	BHI fa_wide
	WORD $0x2558e3e0 // ptrue p0.h
	WORD $0x04614003 // index z3.h, #0, #1
	WORD $0x256c07e3 // whilelt p3.h, wzr, w12
	MOVD ZR, R10
	MOVD ZR, R15
	MOVD $-1, R14
	// Half the possible values set or more: walk each word in chunks.
	MOVD $32767, R8
	CMP R8, R5
	BLS fa_words
	MOVD $1, R11
	LSL R12, R11, R11
	SUB $1, R11, R11 // mask of the chunk's bits
	NEG R12, R13     // minus the chunk size
	B fa_chunkloop

	// Four words at a time.
fa_words:
	CMP $4, R3
	BLO fa_tail
	MOVD (R2), R7
	MOVD 8(R2), R8
	MOVD 16(R2), R9
	MOVD 24(R2), R11
	ORR R8, R7, R6  // the four words ORed, and ANDed: either all are empty,
	ORR R11, R9, R13 // or all are full, or the words have to be looked at
	ORR R13, R6, R6
	CBZ R6, fa_empty4
	AND R8, R7, R7
	AND R11, R9, R9
	AND R9, R7, R7
	CMP R14, R7
	BNE fa_w0
	// All four set end to end: 256 consecutive values, a chunk to the vector
	// store at a time, every lane of the chunk active so that they land side by
	// side. A run of values is usually much longer than four words, so this is
	// where a container made of ranges is decoded.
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
	MOVD R6, R15
	ADD $32, R2, R2
	SUB $4, R3, R3
	B fa_words
fa_w0:
	MOVD (R2), R7
	CBZ R7, fa_w1
	// One value at a time: the index of the lowest set bit is the count of
	// leading zeros of the reversed word.
fa_b0:
	RBIT R7, R8
	CLZ R8, R8
	CMP R5, R10
	BHS fa_fail
	ADD R8, R15, R9
	MOVH R9, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R7, R8
	AND R8, R7, R7
	CBNZ R7, fa_b0
fa_w1:
	ADD $64, R15, R15
	MOVD 8(R2), R7
	CBZ R7, fa_w2
fa_b1:
	RBIT R7, R8
	CLZ R8, R8
	CMP R5, R10
	BHS fa_fail
	ADD R8, R15, R9
	MOVH R9, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R7, R8
	AND R8, R7, R7
	CBNZ R7, fa_b1
fa_w2:
	ADD $64, R15, R15
	MOVD 16(R2), R7
	CBZ R7, fa_w3
fa_b2:
	RBIT R7, R8
	CLZ R8, R8
	CMP R5, R10
	BHS fa_fail
	ADD R8, R15, R9
	MOVH R9, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R7, R8
	AND R8, R7, R7
	CBNZ R7, fa_b2
fa_w3:
	ADD $64, R15, R15
	MOVD 24(R2), R7
	CBZ R7, fa_advance
fa_b3:
	RBIT R7, R8
	CLZ R8, R8
	CMP R5, R10
	BHS fa_fail
	ADD R8, R15, R9
	MOVH R9, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R7, R8
	AND R8, R7, R7
	CBNZ R7, fa_b3
fa_advance:
	ADD $64, R15, R15
	ADD $32, R2, R2
	SUB $4, R3, R3
	B fa_words
fa_empty4:
	ADD $256, R15, R15
	ADD $32, R2, R2
	SUB $4, R3, R3
	B fa_words
	// Fewer than four words left, one at a time.
fa_tail:
	CBZ R3, fa_done
	MOVD (R2), R7
	CBZ R7, fa_tnext
fa_bt:
	RBIT R7, R8
	CLZ R8, R8
	CMP R5, R10
	BHS fa_fail
	ADD R8, R15, R9
	MOVH R9, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R7, R8
	AND R8, R7, R7
	CBNZ R7, fa_bt
fa_tnext:
	ADD $64, R15, R15
	ADD $8, R2, R2
	SUB $1, R3, R3
	B fa_tail

	// A chunk at a time, for the containers that are mostly full.
fa_chunkloop:
	MOVD (R2), R7
	MOVD R15, R6
	CBZ R7, fa_worddone
	CMP R14, R7
	BEQ fa_wfull
fa_chunk:
	AND R11, R7, R8 // the bits of this chunk
	CBZ R8, fa_cskip
	CMP R11, R8
	BNE fa_cbits // a partial chunk cannot be stored with one predicate
	ADD R12, R10, R8
	CMP R5, R8
	BHI fa_fail
	WORD $0x056038c4 // mov z4.h, w6
	WORD $0x04400064 // add z4.h, p0/m, z4.h, z3.h
	WORD $0xe4aa4c84 // st1h {z4.h}, p3, [x4, x10, lsl #1]
	ADD R12, R10, R10
	B fa_cadvance
fa_cbits:
	RBIT R8, R9
	CLZ R9, R9
	CMP R5, R10
	BHS fa_fail
	ADD R9, R6, R14
	MOVH R14, (R4)(R10<<1)
	ADD $1, R10, R10
	SUB $1, R8, R9
	AND R9, R8, R8
	CBNZ R8, fa_cbits
fa_cadvance:
	LSR R12, R7, R7 // on to the next chunk
	ADD R12, R6, R6
	CBNZ R7, fa_chunk
fa_worddone:
	ADD $64, R15, R15
	ADD $8, R2, R2
	SUB $1, R3, R3
	CBNZ R3, fa_chunkloop
fa_done:
	MOVD $1, R1
	MOVB R1, ret+48(FP)
	RET
	// A whole word set end to end: 64 consecutive values, a chunk of them to
	// the vector store at a time, without classifying the chunks one by one.
fa_wfull:
	ADD $64, R15, R9
	ADD R12, R10, R8
	CMP R5, R8
	BHI fa_fail
	WORD $0x056038c4 // mov z4.h, w6
	WORD $0x04400064 // add z4.h, p0/m, z4.h, z3.h
	WORD $0xe4aa4c84 // st1h {z4.h}, p3, [x4, x10, lsl #1]
	ADD R12, R10, R10
	ADD R12, R6, R6
	CMP R9, R6
	BLO fa_wfull
	B fa_worddone
fa_cskip:
	// Nothing set in this chunk: forward to the next set bit, rounded down to a
	// chunk boundary so that the whole empty chunks in between go at once.
	RBIT R7, R8
	CLZ R8, R8
	AND R13, R8, R8
	LSR R8, R7, R7
	ADD R8, R6, R6
	CBNZ R7, fa_chunk
	B fa_worddone
fa_fail:
	MOVD ZR, R1
	MOVB R1, ret+48(FP)
	RET
fa_wide:
	MOVD ZR, R1
	MOVB R1, ret+48(FP)
	RET

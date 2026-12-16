// =============================================================================
// gpu_describe_match.cuh - Stages 3 and 4 on the GPU
//   Stage 3: intensity-centroid orientation + rotated BRIEF (256 bits)
//   Stage 4: brute-force Hamming matching + Lowe's ratio test
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)   (stage owner: Nguyen Hoang Gia Bao)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code.
//
// Stage 3, describeKernel: one thread per keypoint. The BRIEF pattern and the
//   orientation table are read from global memory (V1) or from constant memory
//   (template CONST_TABLES): all threads of a warp read the same pattern entry
//   at the same time, which is the broadcast case constant memory is built for.
// Stage 4:
//   V1         matchKernel: one thread per descriptor of A, loop over all of B
//   MATCH_WARP matchWarpKernel: one WARP per descriptor of A; the 32 lanes scan
//              interleaved descriptors of B (coalesced 16-byte loads) and the
//              (best, index, second best) triples are merged with warp shuffles
//   compactMatchesKernel: keeps the accepted matches in the order of A (V0's
//              order): position = number of accepted matches with a smaller index.
// Integer and IEEE-exact operations only: same descriptors and matches as V0.
// =============================================================================
#pragma once
#include "gpu_common.cuh"
#include "gpu_detect.cuh"

#define MAX_ORIENT_RADIUS 31
__constant__ int8_t c_pattern[256 * 4];
__constant__ int c_umax[MAX_ORIENT_RADIUS + 1];

// ----------------------------------------------------------------------------- stage 3
// lroundf (round half away from zero), written with exact operations only: x - trunc(x)
// is exact for |x| < 2^23, so the result is the correctly rounded one, as glibc's lroundf.
__device__ __forceinline__ int lroundExact(float x)
{
	float t = truncf(x);
	if (fabsf(fsub_rn(x, t)) >= 0.5f)
		t = fadd_rn(t, x < 0 ? -1.0f : 1.0f);
	return (int)t;
}

template <bool CONST_TABLES>
__global__ void describeKernel(const uint8_t * __restrict__ blur, int w, Keypoint * __restrict__ kp,
		const int * __restrict__ counters, const int8_t * __restrict__ gPattern, const int * __restrict__ gUmax,
		int R, Descriptor * __restrict__ desc)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= counters[CNT_KP])
		return;
	const int8_t * pattern = CONST_TABLES ? c_pattern : gPattern;
	const int * umax = CONST_TABLES ? c_umax : gUmax;
	int x = (int)kp[i].x, y = (int)kp[i].y;

	// Orientation: intensity centroid of the circular patch (integer sums, as in V0)
	long long m10 = 0, m01 = 0;
	for (int dy = -R; dy <= R; dy++)
	{
		int u = umax[dy < 0 ? -dy : dy];
		const uint8_t * row = blur + (size_t)(y + dy) * w + x;
		for (int dx = -u; dx <= u; dx++)
		{
			int v = row[dx];
			m10 += dx * v;
			m01 += dy * v;
		}
	}
	kp[i].angle = atan2f((float)m01, (float)m10); // for the figures only
	float ca = 1.0f, sa = 0.0f;
	double r = __dsqrt_rn(dadd_rn(dmul_rn((double)m10, (double)m10), dmul_rn((double)m01, (double)m01)));
	if (r > 0)
	{
		ca = __double2float_rn(ddiv_rn((double)m10, r));
		sa = __double2float_rn(ddiv_rn((double)m01, r));
	}

	// Steered BRIEF: 8 words of 32 bits, built in registers
	Descriptor d;
	for (int wd = 0; wd < 8; wd++)
	{
		uint32_t word = 0;
		for (int b = 0; b < 32; b++)
		{
			const int8_t * p = &pattern[4 * (wd * 32 + b)];
			float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
			int x1 = x + lroundExact(fsub_rn(fmul_rn(ca, p0), fmul_rn(sa, p1)));
			int y1 = y + lroundExact(fadd_rn(fmul_rn(sa, p0), fmul_rn(ca, p1)));
			int x2 = x + lroundExact(fsub_rn(fmul_rn(ca, p2), fmul_rn(sa, p3)));
			int y2 = y + lroundExact(fadd_rn(fmul_rn(sa, p2), fmul_rn(ca, p3)));
			if (blur[(size_t)y1 * w + x1] < blur[(size_t)y2 * w + x2])
				word |= 1u << b;
		}
		d.w[wd] = word;
	}
	desc[i] = d;
}

// ----------------------------------------------------------------------------- stage 4, V1
__global__ void matchKernel(const Descriptor * __restrict__ dA, const Descriptor * __restrict__ dB,
		const int * __restrict__ countersA, const int * __restrict__ countersB, float ratio, int maxHamming,
		int * __restrict__ bestIdxOut, int * __restrict__ bestDistOut, int * __restrict__ valid)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int nA = countersA[CNT_KP], nB = countersB[CNT_KP];
	if (i >= nA)
		return;
	Descriptor a = dA[i];
	int best = 1 << 30, second = 1 << 30, bestIdx = -1;
	for (int j = 0; j < nB; j++)
	{
		int d = 0;
		for (int k = 0; k < 8; k++)
			d += __popc(a.w[k] ^ dB[j].w[k]);
		if (d < best) { second = best; best = d; bestIdx = j; }
		else if (d < second) second = d;
	}
	bestIdxOut[i] = bestIdx;
	bestDistOut[i] = best;
	valid[i] = nB >= 2 && best <= maxHamming && (float)best < fmul_rn(ratio, (float)second);
}

// ----------------------------------------------------------------------------- stage 4, MATCH_WARP
// Merge of two (best, index, second) triples = the two smallest values of the
// union of two multisets. Ties of `best`: the smaller index wins (V0 keeps the
// first j because it uses a strict <).
__device__ __forceinline__ void mergeBest(int & best, int & idx, int & second, int b2, int i2, int s2)
{
	int hi = max(best, b2);
	if (b2 < best || (b2 == best && i2 < idx)) { best = b2; idx = i2; }
	second = min(min(second, s2), hi);
}

__global__ void matchWarpKernel(const Descriptor * __restrict__ dA, const Descriptor * __restrict__ dB,
		const int * __restrict__ countersA, const int * __restrict__ countersB, float ratio, int maxHamming,
		int * __restrict__ bestIdxOut, int * __restrict__ bestDistOut, int * __restrict__ valid)
{
	int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
	int nA = countersA[CNT_KP], nB = countersB[CNT_KP];
	if (warpId >= nA)
		return; // the whole warp leaves together
	const uint4 * qa = reinterpret_cast<const uint4 *>(dA + warpId);
	uint4 a0 = qa[0], a1 = qa[1];
	int best = 1 << 30, second = 1 << 30, bestIdx = 0x7fffffff;
	const uint4 * qb = reinterpret_cast<const uint4 *>(dB);
	for (int j = lane; j < nB; j += 32) // lane scans j = lane, lane + 32, ... (increasing)
	{
		uint4 b0 = __ldg(&qb[2 * j]), b1 = __ldg(&qb[2 * j + 1]);
		int d = __popc(a0.x ^ b0.x) + __popc(a0.y ^ b0.y) + __popc(a0.z ^ b0.z) + __popc(a0.w ^ b0.w)
				+ __popc(a1.x ^ b1.x) + __popc(a1.y ^ b1.y) + __popc(a1.z ^ b1.z) + __popc(a1.w ^ b1.w);
		if (d < best) { second = best; best = d; bestIdx = j; }
		else if (d < second) second = d;
	}
	for (int off = 16; off > 0; off >>= 1)
	{
		int b2 = __shfl_down_sync(0xffffffffu, best, off);
		int i2 = __shfl_down_sync(0xffffffffu, bestIdx, off);
		int s2 = __shfl_down_sync(0xffffffffu, second, off);
		mergeBest(best, bestIdx, second, b2, i2, s2);
	}
	if (lane == 0)
	{
		bestIdxOut[warpId] = bestIdx == 0x7fffffff ? -1 : bestIdx;
		bestDistOut[warpId] = best;
		valid[warpId] = nB >= 2 && best <= maxHamming && (float)best < fmul_rn(ratio, (float)second);
	}
}

// ----------------------------------------------------------------------------- compaction
__global__ void compactMatchesKernel(const int * __restrict__ valid, const int * __restrict__ bestIdx,
		const int * __restrict__ bestDist, const int * __restrict__ countersA, Match * __restrict__ matches,
		int * __restrict__ matchCount)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= countersA[CNT_KP] || !valid[i])
		return;
	int pos = 0;
	for (int j = 0; j < i; j++)
		pos += valid[j];
	Match m;
	m.idxA = i;
	m.idxB = bestIdx[i];
	m.dist = bestDist[i];
	matches[pos] = m;
	atomicAdd(matchCount, 1);
}

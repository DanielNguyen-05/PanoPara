// =============================================================================
// gpu_detect.cuh - Stage 2 on the GPU: FAST-9 + 3x3 non-maximum suppression +
//                  top-K selection (same keypoints, in the same order, as V0)
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)   (stage owner: Le Nhat Khoi)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code.
//
// Pipeline (all on the device, no host round trip: counts stay in device memory
// and the kernels read them):
//   1. fastScoreKernel      one thread per pixel: FAST score (0 = not a corner)
//                           (SMEM variant: the 16-pixel circles are read from a
//                           shared-memory tile with a halo of 3 pixels)
//   2. nmsKernel            one thread per pixel: 3x3 non-maximum suppression;
//                           a local maximum is appended to the candidate list
//                           with atomicAdd and counted in a score histogram
//   3. thresholdKernel      1 thread: from the histogram (scores are integers
//                           < 4096), the score s* of the K-th strongest
//                           candidate, the number of candidates above s* and
//                           the number of ties at s* that must be kept
//                           (DETECT_SCAN variant, thresholdScanKernel: one block
//                           of 1024 threads, 4 bins each, parallel prefix sum
//                           (Hillis-Steele) instead of a 4096-step serial loop)
//   4. selectKernel         one thread per candidate: keep score > s*, put the
//                           ties (score == s*) in a second list
//   5. tieRankKernel        one thread per tie: keep the `need` ties that come
//                           first in raster order (V0's tie-break: y, then x)
//   6. sortKeypointsKernel  one thread per selected keypoint: rank = number of
//                           selected keypoints that are stronger (score desc,
//                           y, x), written at that rank -> V0's exact order
// The order of the atomics does not matter: the selection and the final order
// only depend on the keys (score, y, x), so the keypoints are deterministic.
// =============================================================================
#pragma once
#include "gpu_common.cuh"

#define SCORE_BINS 4096 // FAST scores are integers <= 16 * 255 < 4096

// counters[] of one image (device memory)
enum { CNT_CAND = 0, CNT_TIE, CNT_SEL, CNT_SSTAR, CNT_NABOVE, CNT_NEED, CNT_KP, CNT_SIZE = 8 };

__constant__ int c_fastDx[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
__constant__ int c_fastDy[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};

__device__ __forceinline__ bool hasArc9Dev(uint32_t mask16)
{
	uint32_t m = mask16 | (mask16 << 16);
	uint32_t run = m;
	for (int i = 1; i < 9; i++)
		run &= m >> i;
	return run != 0;
}

// FAST score of the center pixel; fetch(dx, dy) returns the pixel at offset (dx, dy).
// Same integer computation as fastScore() in V0.
template <class Fetch>
__device__ __forceinline__ int fastScoreDev(Fetch fetch, int t)
{
	int p = fetch(0, 0);
	int nb = 0, nd = 0;
	for (int k = 0; k < 16; k += 4)
	{
		int v = fetch(c_fastDx[k], c_fastDy[k]);
		nb += v > p + t;
		nd += v < p - t;
	}
	if (nb < 2 && nd < 2)
		return 0;
	uint32_t brighter = 0, darker = 0;
	int sumB = 0, sumD = 0;
	for (int k = 0; k < 16; k++)
	{
		int v = fetch(c_fastDx[k], c_fastDy[k]);
		if (v > p + t) { brighter |= 1u << k; sumB += v - p - t; }
		else if (v < p - t) { darker |= 1u << k; sumD += p - v - t; }
	}
	bool corner = hasArc9Dev(brighter) || hasArc9Dev(darker);
	return corner ? max(sumB, sumD) : 0;
}

// ----------------------------------------------------------------------------- 1. FAST score
__global__ void fastScoreKernel(const uint8_t * __restrict__ gray, float * __restrict__ score,
		int w, int h, int border, int t)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= w || y >= h)
		return;
	float s = 0;
	if (x >= border && x < w - border && y >= border && y < h - border)
	{
		const uint8_t * c = gray + (size_t)y * w + x;
		s = (float)fastScoreDev([&](int dx, int dy) { return (int)c[dy * w + dx]; }, t);
	}
	score[(size_t)y * w + x] = s;
}

// SMEM variant: tile of TILE_X x TILE_Y pixels + halo of 3 pixels in shared memory
#define FAST_HALO 3
__global__ void fastScoreSmemKernel(const uint8_t * __restrict__ gray, float * __restrict__ score,
		int w, int h, int border, int t)
{
	__shared__ uint8_t tile[TILE_Y + 2 * FAST_HALO][TILE_X + 2 * FAST_HALO];
	int x0 = blockIdx.x * TILE_X, y0 = blockIdx.y * TILE_Y;
	int tx = threadIdx.x, ty = threadIdx.y;
	for (int r = ty; r < TILE_Y + 2 * FAST_HALO; r += TILE_Y)
		for (int c = tx; c < TILE_X + 2 * FAST_HALO; c += TILE_X)
		{
			int gy = clampDev(y0 - FAST_HALO + r, 0, h - 1), gx = clampDev(x0 - FAST_HALO + c, 0, w - 1);
			tile[r][c] = gray[(size_t)gy * w + gx];
		}
	__syncthreads();
	int x = x0 + tx, y = y0 + ty;
	if (x >= w || y >= h)
		return;
	float s = 0;
	if (x >= border && x < w - border && y >= border && y < h - border)
	{
		int cy = ty + FAST_HALO, cx = tx + FAST_HALO;
		s = (float)fastScoreDev([&](int dx, int dy) { return (int)tile[cy + dy][cx + dx]; }, t);
	}
	score[(size_t)y * w + x] = s;
}

// ----------------------------------------------------------------------------- 2. NMS + candidates
// Same rule as V0: a pixel is kept if it is strictly greater than the neighbours
// that come before it in raster order and greater or equal to the neighbours
// after it, i.e. between two equal neighbours the first one wins.
__global__ void nmsKernel(const float * __restrict__ score, int w, int h, int border,
		int * __restrict__ cand, int * __restrict__ candScore, int * __restrict__ counters, int * __restrict__ hist)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x < border || x >= w - border || y < border || y >= h - border)
		return;
	float s = score[(size_t)y * w + x];
	if (s <= 0)
		return;
	for (int dy = -1; dy <= 1; dy++)
		for (int dx = -1; dx <= 1; dx++)
		{
			if (dx == 0 && dy == 0)
				continue;
			float n = score[(size_t)(y + dy) * w + x + dx];
			bool before = dy < 0 || (dy == 0 && dx < 0);
			if (before ? n >= s : n > s)
				return;
		}
	int slot = atomicAdd(&counters[CNT_CAND], 1);
	cand[slot] = y * w + x;           // pixel index = raster order key (y, x)
	candScore[slot] = (int)s;
	atomicAdd(&hist[(int)s], 1);
}

// ----------------------------------------------------------------------------- 3. threshold
__global__ void thresholdKernel(const int * __restrict__ hist, int * __restrict__ counters, int K)
{
	int n = counters[CNT_CAND];
	int sStar = 0, nAbove = n, need = 0;
	if (n > K)
	{
		int cum = 0;
		for (int s = SCORE_BINS - 1; s >= 1; s--)
		{
			if (cum + hist[s] >= K)
			{
				sStar = s;
				nAbove = cum;
				need = K - cum;
				break;
			}
			cum += hist[s];
		}
	}
	counters[CNT_SSTAR] = sStar;  // keep score > sStar ...
	counters[CNT_NABOVE] = nAbove;
	counters[CNT_NEED] = need;    // ... plus the first `need` ties at sStar
}

// DETECT_SCAN: <<<1, SCAN_THREADS>>>. Thread t owns the bins 4095 - 4t ... 4092 - 4t
// (from the strongest score down); an inclusive scan of the per-thread sums gives,
// for each thread, the number of candidates in the stronger bins; the thread whose
// range contains the K-th candidate finishes with a 4-step serial loop.
#define SCAN_THREADS 1024
#define SCAN_BINS_PER_THREAD (SCORE_BINS / SCAN_THREADS)
__global__ void thresholdScanKernel(const int * __restrict__ hist, int * __restrict__ counters, int K)
{
	__shared__ int part[SCAN_THREADS];
	int t = threadIdx.x;
	int n = counters[CNT_CAND];
	if (n <= K) // uniform: every thread leaves
	{
		if (t == 0) { counters[CNT_SSTAR] = 0; counters[CNT_NABOVE] = n; counters[CNT_NEED] = 0; }
		return;
	}
	int top = SCORE_BINS - 1 - SCAN_BINS_PER_THREAD * t;
	int h[SCAN_BINS_PER_THREAD], sum = 0;
	for (int k = 0; k < SCAN_BINS_PER_THREAD; k++)
	{
		int bin = top - k;
		h[k] = bin >= 1 ? hist[bin] : 0; // bin 0 = not a corner
		sum += h[k];
	}
	part[t] = sum;
	__syncthreads();
	for (int off = 1; off < SCAN_THREADS; off <<= 1)
	{
		int v = t >= off ? part[t - off] : 0;
		__syncthreads();
		part[t] += v;
		__syncthreads();
	}
	int before = t ? part[t - 1] : 0; // candidates with a stronger score than my bins
	if (before < K && K <= before + sum)
	{
		int cum = before;
		for (int k = 0; k < SCAN_BINS_PER_THREAD; k++)
		{
			if (cum + h[k] >= K)
			{
				counters[CNT_SSTAR] = top - k;
				counters[CNT_NABOVE] = cum;
				counters[CNT_NEED] = K - cum;
				break;
			}
			cum += h[k];
		}
	}
}

// ----------------------------------------------------------------------------- 4. select
__global__ void selectKernel(const int * __restrict__ candScore, int * __restrict__ counters,
		int * __restrict__ sel, int * __restrict__ tie)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= counters[CNT_CAND])
		return;
	int s = candScore[i], sStar = counters[CNT_SSTAR];
	if (s > sStar)
		sel[atomicAdd(&counters[CNT_SEL], 1)] = i;
	else if (s == sStar && counters[CNT_NEED] > 0)
		tie[atomicAdd(&counters[CNT_TIE], 1)] = i;
}

// ----------------------------------------------------------------------------- 5. ties
__global__ void tieRankKernel(const int * __restrict__ cand, const int * __restrict__ tie,
		int * __restrict__ counters, int * __restrict__ sel)
{
	int t = blockIdx.x * blockDim.x + threadIdx.x;
	int nTie = counters[CNT_TIE];
	if (t >= nTie)
		return;
	int p = cand[tie[t]], rank = 0;
	for (int u = 0; u < nTie; u++)
		rank += cand[tie[u]] < p;
	if (rank < counters[CNT_NEED])
		sel[atomicAdd(&counters[CNT_SEL], 1)] = tie[t];
}

// ----------------------------------------------------------------------------- 6. sort
__global__ void sortKeypointsKernel(const int * __restrict__ cand, const int * __restrict__ candScore,
		const int * __restrict__ sel, int * __restrict__ counters, int w, Keypoint * __restrict__ kp)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int n = counters[CNT_SEL];
	if (i == 0)
		counters[CNT_KP] = n;
	if (i >= n)
		return;
	int si = candScore[sel[i]], pi = cand[sel[i]], rank = 0;
	for (int j = 0; j < n; j++)
	{
		int sj = candScore[sel[j]], pj = cand[sel[j]];
		rank += sj > si || (sj == si && pj < pi);
	}
	Keypoint k;
	k.x = (float)(pi % w);
	k.y = (float)(pi / w);
	k.score = (float)si;
	k.angle = 0;
	kp[rank] = k;
}

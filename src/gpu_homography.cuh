// =============================================================================
// gpu_homography.cuh - Stage 5 on the GPU: RANSAC with the 4-point DLT, then
//                      least-squares refinement on the inliers
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)   (stage owner: Le Nhat Khoi)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code; the algorithms are those of V0
// (Fischler & Bolles 1981; Hartley & Zisserman, ch. 4).
//
// The RANSAC samples are generated on the host with the same seed as V0, so
// every version tests exactly the same 2000 hypotheses.
//   V1          ransacKernel: one thread per hypothesis (8x8 solve + inlier count)
//   RANSAC_WARP ransacWarpKernel: one WARP per hypothesis; the 32 lanes solve the
//               same 8x8 system (no divergence) and share the inlier count,
//               reduced with warp shuffles
// Best hypothesis: atomicMax on a 64-bit key (count + 1) << 32 | (~index), i.e.
//   the largest count, and on ties the smallest index (V0: the first one wins).
// refineKernel (one block): V0's least-squares refinement. Every sum is computed
//   by ONE thread in the order of the inliers (one thread per element of the
//   normal equations, 72 in parallel), so the result is identical to V0's
//   sequential loops; inlier counts use all threads of the block.
// All double operations use dadd/dmul/... (no FMA): the same H as V0.
// =============================================================================
#pragma once
#include "gpu_common.cuh"

// Gaussian elimination with partial pivoting (same operations as solveLinear in V0)
__device__ bool solveLinearDev(double * A, double * b, double * x, int n)
{
	for (int col = 0; col < n; col++)
	{
		int piv = col;
		for (int r = col + 1; r < n; r++)
			if (fabs(A[r * n + col]) > fabs(A[piv * n + col]))
				piv = r;
		if (fabs(A[piv * n + col]) < 1e-12)
			return false;
		if (piv != col)
		{
			for (int c = 0; c < n; c++)
			{
				double t = A[col * n + c];
				A[col * n + c] = A[piv * n + c];
				A[piv * n + c] = t;
			}
			double t = b[col];
			b[col] = b[piv];
			b[piv] = t;
		}
		for (int r = col + 1; r < n; r++)
		{
			double f = ddiv_rn(A[r * n + col], A[col * n + col]);
			for (int c = col; c < n; c++)
				A[r * n + c] = dsub_rn(A[r * n + c], dmul_rn(f, A[col * n + c]));
			b[r] = dsub_rn(b[r], dmul_rn(f, b[col]));
		}
	}
	for (int r = n - 1; r >= 0; r--)
	{
		double s = b[r];
		for (int c = r + 1; c < n; c++)
			s = dsub_rn(s, dmul_rn(A[r * n + c], x[c]));
		x[r] = ddiv_rn(s, A[r * n + r]);
	}
	return true;
}

// Homography (h33 = 1) from 4 correspondences (indices s[0..3]) src (B) -> dst (A)
__device__ bool homographyFrom4Dev(const float * sx, const float * sy, const float * dx, const float * dy,
		const int * s, double H[9])
{
	double A[64], b[8], h[8];
	for (int k = 0; k < 4; k++)
	{
		double x = sx[s[k]], y = sy[s[k]], u = dx[s[k]], v = dy[s[k]];
		double * r1 = &A[(2 * k) * 8], * r2 = &A[(2 * k + 1) * 8];
		r1[0] = x; r1[1] = y; r1[2] = 1; r1[3] = 0; r1[4] = 0; r1[5] = 0; r1[6] = dmul_rn(-u, x); r1[7] = dmul_rn(-u, y);
		r2[0] = 0; r2[1] = 0; r2[2] = 0; r2[3] = x; r2[4] = y; r2[5] = 1; r2[6] = dmul_rn(-v, x); r2[7] = dmul_rn(-v, y);
		b[2 * k] = u;
		b[2 * k + 1] = v;
	}
	if (!solveLinearDev(A, b, h, 8))
		return false;
	for (int i = 0; i < 8; i++)
		H[i] = h[i];
	H[8] = 1;
	return true;
}

// Inlier test of correspondence i (same expression as countInliers in V0)
__device__ __forceinline__ bool isInlier(const double * H, float sxi, float syi, float dxi, float dyi, double thr2)
{
	double x = sxi, y = syi;
	double w = dadd_rn(dadd_rn(dmul_rn(H[6], x), dmul_rn(H[7], y)), H[8]);
	if (!(fabs(w) > 1e-12))
		return false;
	double u = dsub_rn(ddiv_rn(dadd_rn(dadd_rn(dmul_rn(H[0], x), dmul_rn(H[1], y)), H[2]), w), (double)dxi);
	double v = dsub_rn(ddiv_rn(dadd_rn(dadd_rn(dmul_rn(H[3], x), dmul_rn(H[4], y)), H[5]), w), (double)dyi);
	return dadd_rn(dmul_rn(u, u), dmul_rn(v, v)) < thr2;
}

// Correspondences: source = keypoint of B, destination = keypoint of A
__global__ void buildCorrKernel(const Keypoint * __restrict__ kA, const Keypoint * __restrict__ kB,
		const Match * __restrict__ matches, int n, float * sx, float * sy, float * dx, float * dy)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	Match m = matches[i];
	sx[i] = kB[m.idxB].x; sy[i] = kB[m.idxB].y;
	dx[i] = kA[m.idxA].x; dy[i] = kA[m.idxA].y;
}

__device__ __forceinline__ unsigned long long ransacKey(int count, int it)
{
	return ((unsigned long long)(count + 1) << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned)it);
}

// ----------------------------------------------------------------------------- V1: thread per hypothesis
__global__ void ransacKernel(const float * __restrict__ sx, const float * __restrict__ sy,
		const float * __restrict__ dx, const float * __restrict__ dy, int n, const int * __restrict__ samples,
		int iters, double thr2, double * __restrict__ hyps, unsigned long long * __restrict__ bestKey)
{
	int it = blockIdx.x * blockDim.x + threadIdx.x;
	if (it >= iters)
		return;
	double H[9];
	if (!homographyFrom4Dev(sx, sy, dx, dy, samples + 4 * it, H))
		return; // degenerate sample
	int c = 0;
	for (int i = 0; i < n; i++)
		c += isInlier(H, sx[i], sy[i], dx[i], dy[i], thr2);
	for (int k = 0; k < 9; k++)
		hyps[9 * it + k] = H[k];
	atomicMax(bestKey, ransacKey(c, it));
}

// ----------------------------------------------------------------------------- RANSAC_WARP: warp per hypothesis
__global__ void ransacWarpKernel(const float * __restrict__ sx, const float * __restrict__ sy,
		const float * __restrict__ dx, const float * __restrict__ dy, int n, const int * __restrict__ samples,
		int iters, double thr2, double * __restrict__ hyps, unsigned long long * __restrict__ bestKey)
{
	int it = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
	if (it >= iters)
		return; // whole warp
	double H[9];
	if (!homographyFrom4Dev(sx, sy, dx, dy, samples + 4 * it, H)) // same result in every lane
		return;
	int c = 0;
	for (int i = lane; i < n; i += 32) // coalesced reads of the correspondences
		c += isInlier(H, sx[i], sy[i], dx[i], dy[i], thr2);
	for (int off = 16; off > 0; off >>= 1)
		c += __shfl_down_sync(0xffffffffu, c, off);
	if (lane < 9)
		hyps[9 * it + lane] = H[lane];
	if (lane == 0)
		atomicMax(bestKey, ransacKey(c, it));
}

// ----------------------------------------------------------------------------- refinement
#define REFINE_THREADS 128

// Count the inliers of H (shared) with all threads; writes the mask; returns the count
__device__ int blockCountInliers(const double * H, const float * sx, const float * sy, const float * dx,
		const float * dy, int n, double thr2, uint8_t * mask, int * sCount)
{
	if (threadIdx.x == 0)
		*sCount = 0;
	__syncthreads();
	int c = 0;
	for (int i = threadIdx.x; i < n; i += blockDim.x)
	{
		bool in = isInlier(H, sx[i], sy[i], dx[i], dy[i], thr2);
		mask[i] = in;
		c += in;
	}
	atomicAdd(sCount, c); // integer: the order does not matter
	__syncthreads();
	int total = *sCount;
	__syncthreads();
	return total;
}


// Solve the normal equations and undo the normalization (one thread; same operations as
// homographyLeastSquares in V0). st = {msx, msy, mdx, mdy, ds, dd, ss, sd}. Returns false on failure.
__device__ bool solveAndDenormalize(double * ATA, double * ATb, const double * st, double * R)
{
	double h[8];
	if (!solveLinearDev(ATA, ATb, h, 8))
		return false;
	double msx = st[0], msy = st[1], mdx = st[2], mdy = st[3], ss = st[6], sd = st[7];
	double Hn[9] = {h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1};
	double Ts[9] = {ss, 0, dmul_rn(-ss, msx), 0, ss, dmul_rn(-ss, msy), 0, 0, 1};
	double TdInv[9] = {ddiv_rn(1, sd), 0, mdx, 0, ddiv_rn(1, sd), mdy, 0, 0, 1};
	double tmp[9];
	for (int r = 0; r < 3; r++)
		for (int c = 0; c < 3; c++)
			tmp[r * 3 + c] = dadd_rn(dadd_rn(dmul_rn(Hn[r * 3 + 0], Ts[0 * 3 + c]), dmul_rn(Hn[r * 3 + 1], Ts[1 * 3 + c])),
					dmul_rn(Hn[r * 3 + 2], Ts[2 * 3 + c]));
	for (int r = 0; r < 3; r++)
		for (int c = 0; c < 3; c++)
			R[r * 3 + c] = dadd_rn(dadd_rn(dmul_rn(TdInv[r * 3 + 0], tmp[0 * 3 + c]), dmul_rn(TdInv[r * 3 + 1], tmp[1 * 3 + c])),
					dmul_rn(TdInv[r * 3 + 2], tmp[2 * 3 + c]));
	if (fabs(R[8]) < 1e-12)
		return false;
	for (int i = 0; i < 9; i++)
		R[i] = ddiv_rn(R[i], R[8]);
	return true;
}

// info[0] = number of inliers, info[1] = ok (numInliers >= minInliers)
__global__ void refineKernel(const float * __restrict__ sx, const float * __restrict__ sy,
		const float * __restrict__ dx, const float * __restrict__ dy, int n, const double * __restrict__ hyps,
		const unsigned long long * __restrict__ bestKey, double thr2, int refineIters, int minInliers,
		uint8_t * mask, uint8_t * mask2, int * idxList, double * Hout, int * info)
{
	__shared__ double H[9], R[9], ATA[64], ATb[8], st[8];
	__shared__ int sCount, sNum, sM, sStop;
	int tid = threadIdx.x;
	unsigned long long key = *bestKey;
	int bestCount = key == 0 ? -1 : (int)(key >> 32) - 1;
	if (bestCount < 4)
	{
		// V0: H stays the identity, no inliers
		if (tid < 9) Hout[tid] = (tid % 4 == 0) ? 1.0 : 0.0;
		for (int i = tid; i < n; i += blockDim.x) mask[i] = 0;
		if (tid == 0) { info[0] = 0; info[1] = 0; }
		return;
	}
	int it = (int)(0xFFFFFFFFu - (unsigned)(key & 0xFFFFFFFFull));
	if (tid < 9)
		H[tid] = hyps[9 * it + tid];
	__syncthreads();
	int num = blockCountInliers(H, sx, sy, dx, dy, n, thr2, mask, &sCount);
	if (tid == 0) sNum = num;
	__syncthreads();

	for (int iter = 0; iter < refineIters; iter++)
	{
		// Inlier indices in increasing order (V0 visits the inliers in this order)
		if (tid == 0)
		{
			int m = 0;
			for (int i = 0; i < n; i++)
				if (mask[i]) idxList[m++] = i;
			sM = m;
			sStop = m < 4; // homographyLeastSquares fails with fewer than 4 points
		}
		__syncthreads();
		if (sStop)
			break;
		int m = sM;
		// Means (4 threads, each one sum in the inlier order)
		if (tid < 4)
		{
			const float * a = tid == 0 ? sx : tid == 1 ? sy : tid == 2 ? dx : dy;
			double s = 0;
			for (int k = 0; k < m; k++)
				s = dadd_rn(s, (double)a[idxList[k]]);
			st[tid] = ddiv_rn(s, (double)m);
		}
		__syncthreads();
		// Mean distances to the centroid (2 threads)
		if (tid < 2)
		{
			const float * ax = tid == 0 ? sx : dx, * ay = tid == 0 ? sy : dy;
			double mx = st[2 * tid], my = st[2 * tid + 1], s = 0;
			for (int k = 0; k < m; k++)
			{
				double ex = dsub_rn((double)ax[idxList[k]], mx), ey = dsub_rn((double)ay[idxList[k]], my);
				s = dadd_rn(s, __dsqrt_rn(dadd_rn(dmul_rn(ex, ex), dmul_rn(ey, ey))));
			}
			st[4 + tid] = s;
		}
		__syncthreads();
		if (tid == 0)
		{
			double sqrt2 = __dsqrt_rn(2.0);
			st[6] = ddiv_rn(dmul_rn(sqrt2, (double)m), fmax(st[4], 1e-9)); // ss
			st[7] = ddiv_rn(dmul_rn(sqrt2, (double)m), fmax(st[5], 1e-9)); // sd
		}
		__syncthreads();
		// Normal equations: thread e < 64 computes ATA[e], thread 64 + a computes ATb[a],
		// each one as a sequential sum over the inliers (same order as V0)
		if (tid < 72)
		{
			int a = tid < 64 ? tid / 8 : tid - 64, c = tid % 8;
			double msx = st[0], msy = st[1], mdx = st[2], mdy = st[3], ss = st[6], sd = st[7], acc = 0;
			for (int k = 0; k < m; k++)
			{
				int i = idxList[k];
				double x = dmul_rn(dsub_rn((double)sx[i], msx), ss), y = dmul_rn(dsub_rn((double)sy[i], msy), ss);
				double u = dmul_rn(dsub_rn((double)dx[i], mdx), sd), v = dmul_rn(dsub_rn((double)dy[i], mdy), sd);
				double r1[8] = {x, y, 1, 0, 0, 0, dmul_rn(-u, x), dmul_rn(-u, y)};
				double r2[8] = {0, 0, 0, x, y, 1, dmul_rn(-v, x), dmul_rn(-v, y)};
				if (tid < 64)
					acc = dadd_rn(acc, dadd_rn(dmul_rn(r1[a], r1[c]), dmul_rn(r2[a], r2[c])));
				else
					acc = dadd_rn(acc, dadd_rn(dmul_rn(r1[a], u), dmul_rn(r2[a], v)));
			}
			if (tid < 64) ATA[tid] = acc; else ATb[a] = acc;
		}
		__syncthreads();
		// Solve, denormalize (one thread, as V0)
		if (tid == 0)
			sStop = !solveAndDenormalize(ATA, ATb, st, R);
		__syncthreads();
		if (sStop)
			break;
		int c2 = blockCountInliers(R, sx, sy, dx, dy, n, thr2, mask2, &sCount);
		if (c2 < sNum / 2) // V0's safety rule: never accept a fit that loses most inliers
			break;         // (c2 and sNum are the same in every thread: uniform branch)
		if (tid < 9)
			H[tid] = R[tid];
		for (int i = tid; i < n; i += blockDim.x)
			mask[i] = mask2[i];
		__syncthreads();
		if (tid == 0)
			sNum = c2;
		__syncthreads();
	}
	if (tid < 9)
		Hout[tid] = H[tid];
	if (tid == 0)
	{
		info[0] = sNum;
		info[1] = sNum >= minInliers;
	}
}

// ----------------------------------------------------------------------------- RANSAC_HYBRID
// One block = 32 hypotheses. Warp 0 solves the 32 systems, one per lane (like V1: the 32
// lanes do 32 DIFFERENT useful solves at once, which matters on the T4 where double
// precision runs at 1/32 of the float rate), the 9 numbers go to shared memory; then the
// 8 warps of the block count the inliers, one hypothesis per warp at a time, the 32 lanes
// splitting the matches (coalesced) and reducing with warp shuffles.
#define HYB_HYPS 32
#define HYB_THREADS 256
__global__ void ransacHybridKernel(const float * __restrict__ sx, const float * __restrict__ sy,
		const float * __restrict__ dx, const float * __restrict__ dy, int n, const int * __restrict__ samples,
		int iters, double thr2, double * __restrict__ hyps, unsigned long long * __restrict__ bestKey)
{
	__shared__ double sH[HYB_HYPS][9];
	__shared__ int sOk[HYB_HYPS];
	int base = blockIdx.x * HYB_HYPS, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	if (tid < HYB_HYPS)
	{
		int it = base + tid;
		double H[9];
		bool ok = it < iters && homographyFrom4Dev(sx, sy, dx, dy, samples + 4 * it, H);
		sOk[tid] = ok;
		if (ok)
			for (int k = 0; k < 9; k++)
			{
				sH[tid][k] = H[k];
				hyps[9 * it + k] = H[k];
			}
	}
	__syncthreads();
	for (int j = warp; j < HYB_HYPS; j += HYB_THREADS / 32)
	{
		if (!sOk[j]) // same value for the whole warp
			continue;
		int c = 0;
		for (int i = lane; i < n; i += 32)
			c += isInlier(sH[j], sx[i], sy[i], dx[i], dy[i], thr2);
		for (int off = 16; off > 0; off >>= 1)
			c += __shfl_down_sync(0xffffffffu, c, off);
		if (lane == 0)
			atomicMax(bestKey, ransacKey(c, base + j));
	}
}

// ----------------------------------------------------------------------------- REFINE (fast)
// Same refinement as refineKernel, but every piece of work that does not depend on the
// summation order is done in parallel, and the sequential sums read contiguous arrays:
//   1. the inliers are compacted IN ORDER with a block scan (prefix sum of the mask)
//      into contiguous arrays (no more idxList[k] -> sx[i] dependent loads),
//   2. the distances to the centroid (a sqrt each) are computed in parallel,
//   3. the normalized coordinates x, y, u, v and the products -u x, -u y, -v x, -v y
//      are computed in parallel, once per inlier (V1: recomputed by each of the 72 threads),
//   4. only the sums stay sequential (one thread per sum, in the order of the inliers),
//      so every value is still identical to V0.
#define REFINE_FAST_THREADS 256

// Ordered compaction of the inliers (mask) of the n correspondences into c[0..3][0..m)
__device__ int compactInliers(const uint8_t * mask, int n, const float * sx, const float * sy,
		const float * dx, const float * dy, float * c0, float * c1, float * c2, float * c3, int * sScan, int * sBase)
{
	int tid = threadIdx.x, bd = blockDim.x;
	if (tid == 0) *sBase = 0;
	__syncthreads();
	for (int start = 0; start < n; start += bd)
	{
		int i = start + tid, f = i < n ? mask[i] : 0;
		sScan[tid] = f;
		__syncthreads();
		for (int off = 1; off < bd; off <<= 1) // inclusive Hillis-Steele scan
		{
			int v = tid >= off ? sScan[tid - off] : 0;
			__syncthreads();
			sScan[tid] += v;
			__syncthreads();
		}
		if (f)
		{
			int pos = *sBase + sScan[tid] - 1;
			c0[pos] = sx[i]; c1[pos] = sy[i]; c2[pos] = dx[i]; c3[pos] = dy[i];
		}
		__syncthreads();
		if (tid == bd - 1) *sBase += sScan[tid];
		__syncthreads();
	}
	return *sBase;
}

// work: float scratch of 4 * cap, dwork: double scratch of 10 * cap (cap >= n)
__global__ void refineFastKernel(const float * __restrict__ sx, const float * __restrict__ sy,
		const float * __restrict__ dx, const float * __restrict__ dy, int n, const double * __restrict__ hyps,
		const unsigned long long * __restrict__ bestKey, double thr2, int refineIters, int minInliers,
		uint8_t * mask, uint8_t * mask2, float * work, double * dwork, int cap, double * Hout, int * info)
{
	__shared__ double H[9], R[9], ATA[64], ATb[8], st[8];
	__shared__ int sCount, sNum, sStop, sBase;
	__shared__ int sScan[REFINE_FAST_THREADS];
	int tid = threadIdx.x, bd = blockDim.x;
	unsigned long long key = *bestKey;
	int bestCount = key == 0 ? -1 : (int)(key >> 32) - 1;
	if (bestCount < 4)
	{
		if (tid < 9) Hout[tid] = (tid % 4 == 0) ? 1.0 : 0.0;
		for (int i = tid; i < n; i += bd) mask[i] = 0;
		if (tid == 0) { info[0] = 0; info[1] = 0; }
		return;
	}
	float * csx = work, * csy = work + cap, * cdx = work + 2 * cap, * cdy = work + 3 * cap;
	double * distS = dwork, * distD = dwork + cap;
	double * NX = dwork + 2 * cap, * NY = dwork + 3 * cap, * NU = dwork + 4 * cap, * NV = dwork + 5 * cap;
	double * P6 = dwork + 6 * cap, * P7 = dwork + 7 * cap, * Q6 = dwork + 8 * cap, * Q7 = dwork + 9 * cap;

	int it = (int)(0xFFFFFFFFu - (unsigned)(key & 0xFFFFFFFFull));
	if (tid < 9)
		H[tid] = hyps[9 * it + tid];
	__syncthreads();
	int num = blockCountInliers(H, sx, sy, dx, dy, n, thr2, mask, &sCount);
	if (tid == 0) sNum = num;
	__syncthreads();

	for (int iter = 0; iter < refineIters; iter++)
	{
		int m = compactInliers(mask, n, sx, sy, dx, dy, csx, csy, cdx, cdy, sScan, &sBase);
		if (m < 4) // uniform
			break;
		// Means: one sequential sum per thread, contiguous reads
		if (tid < 4)
		{
			const float * a = tid == 0 ? csx : tid == 1 ? csy : tid == 2 ? cdx : cdy;
			double s = 0;
			for (int k = 0; k < m; k++)
				s = dadd_rn(s, (double)a[k]);
			st[tid] = ddiv_rn(s, (double)m);
		}
		__syncthreads();
		// Distances to the centroid: in parallel
		for (int k = tid; k < m; k += bd)
		{
			double ex = dsub_rn((double)csx[k], st[0]), ey = dsub_rn((double)csy[k], st[1]);
			distS[k] = __dsqrt_rn(dadd_rn(dmul_rn(ex, ex), dmul_rn(ey, ey)));
			double fx = dsub_rn((double)cdx[k], st[2]), fy = dsub_rn((double)cdy[k], st[3]);
			distD[k] = __dsqrt_rn(dadd_rn(dmul_rn(fx, fx), dmul_rn(fy, fy)));
		}
		__syncthreads();
		if (tid < 2)
		{
			const double * d = tid == 0 ? distS : distD;
			double s = 0;
			for (int k = 0; k < m; k++)
				s = dadd_rn(s, d[k]);
			st[4 + tid] = s;
		}
		__syncthreads();
		if (tid == 0)
		{
			double sqrt2 = __dsqrt_rn(2.0);
			st[6] = ddiv_rn(dmul_rn(sqrt2, (double)m), fmax(st[4], 1e-9));
			st[7] = ddiv_rn(dmul_rn(sqrt2, (double)m), fmax(st[5], 1e-9));
		}
		__syncthreads();
		// Normalized coordinates and products: in parallel, once per inlier
		for (int k = tid; k < m; k += bd)
		{
			double x = dmul_rn(dsub_rn((double)csx[k], st[0]), st[6]), y = dmul_rn(dsub_rn((double)csy[k], st[1]), st[6]);
			double u = dmul_rn(dsub_rn((double)cdx[k], st[2]), st[7]), v = dmul_rn(dsub_rn((double)cdy[k], st[3]), st[7]);
			NX[k] = x; NY[k] = y; NU[k] = u; NV[k] = v;
			P6[k] = dmul_rn(-u, x); P7[k] = dmul_rn(-u, y); Q6[k] = dmul_rn(-v, x); Q7[k] = dmul_rn(-v, y);
		}
		__syncthreads();
		// Normal equations: 72 sequential sums in parallel (row r1 = {x, y, 1, 0, 0, 0, -ux, -uy},
		// r2 = {0, 0, 0, x, y, 1, -vx, -vy}); a row entry is a constant or one of the arrays
		if (tid < 72)
		{
			int a = tid < 64 ? tid / 8 : tid - 64, c = tid % 8;
			const double * r1cols[8] = {NX, NY, nullptr, nullptr, nullptr, nullptr, P6, P7};
			const double r1const[8] = {0, 0, 1, 0, 0, 0, 0, 0};
			const double * r2cols[8] = {nullptr, nullptr, nullptr, NX, NY, nullptr, Q6, Q7};
			const double r2const[8] = {0, 0, 0, 0, 0, 1, 0, 0};
			const double * pa1 = r1cols[a], * pa2 = r2cols[a];
			double ka1 = r1const[a], ka2 = r2const[a];
			const double * pc1 = tid < 64 ? r1cols[c] : NU, * pc2 = tid < 64 ? r2cols[c] : NV;
			double kc1 = tid < 64 ? r1const[c] : 0, kc2 = tid < 64 ? r2const[c] : 0;
			double acc = 0;
			for (int k = 0; k < m; k++)
			{
				double a1 = pa1 ? pa1[k] : ka1, a2 = pa2 ? pa2[k] : ka2;
				double c1 = pc1 ? pc1[k] : kc1, c2 = pc2 ? pc2[k] : kc2;
				acc = dadd_rn(acc, dadd_rn(dmul_rn(a1, c1), dmul_rn(a2, c2)));
			}
			if (tid < 64) ATA[tid] = acc; else ATb[a] = acc;
		}
		__syncthreads();
		if (tid == 0)
			sStop = !solveAndDenormalize(ATA, ATb, st, R);
		__syncthreads();
		if (sStop)
			break;
		int c2 = blockCountInliers(R, sx, sy, dx, dy, n, thr2, mask2, &sCount);
		if (c2 < sNum / 2)
			break;
		if (tid < 9)
			H[tid] = R[tid];
		for (int i = tid; i < n; i += bd)
			mask[i] = mask2[i];
		__syncthreads();
		if (tid == 0)
			sNum = c2;
		__syncthreads();
	}
	if (tid < 9)
		Hout[tid] = H[tid];
	if (tid == 0)
	{
		info[0] = sNum;
		info[1] = sNum >= minInliers;
	}
}

// =============================================================================
// gpu_warp.cuh - Stage 6 on the GPU: inverse warping of B, bilinear sampling,
//                feathering with A
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)   (stage owner: Nguyen Hai Dang)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code.
//
// The canvas (size, offset of A, H^-1) is computed on the host from the 9
// numbers of H, exactly as in V0 (computeCanvas). The kernels work on a range
// [p0, p1) of flat pixel indices, so that the canvas can be processed in strips
// (CUDA-streams optimization: warp strip k+1 while strip k is copied back).
//   V1       warpBlendKernel: one thread per output pixel, 3 byte stores
//   WARP_VEC warpBlendVecKernel: one thread computes 4 consecutive pixels
//            (12 bytes); the block assembles its 512 pixels in shared memory and
//            writes them back with fully coalesced 32-bit stores
// Same float operations as V0 in the same order (no FMA): identical panorama.
// =============================================================================
#pragma once
#include "gpu_common.cuh"

struct WarpParams {
	const uint8_t * A; int aw, ah;
	const uint8_t * B; int bw, bh;
	int W, H, offX, offY;
	float hi[9];
};

// Bilinear sample of channel ch of B at (x, y) (same as sampleBilinear in V0)
__device__ __forceinline__ float bilinearDev(const uint8_t * __restrict__ B, int bw, int bh, float x, float y, int ch)
{
	int x0 = (int)floorf(x), y0 = (int)floorf(y);
	int x1 = min(x0 + 1, bw - 1), y1 = min(y0 + 1, bh - 1);
	float fx = fsub_rn(x, (float)x0), fy = fsub_rn(y, (float)y0);
	float p00 = __ldg(&B[((size_t)y0 * bw + x0) * 3 + ch]), p01 = __ldg(&B[((size_t)y0 * bw + x1) * 3 + ch]);
	float p10 = __ldg(&B[((size_t)y1 * bw + x0) * 3 + ch]), p11 = __ldg(&B[((size_t)y1 * bw + x1) * 3 + ch]);
	float gx = fsub_rn(1.0f, fx);
	return fadd_rn(fmul_rn(fsub_rn(1.0f, fy), fadd_rn(fmul_rn(gx, p00), fmul_rn(fx, p01))),
			fmul_rn(fy, fadd_rn(fmul_rn(gx, p10), fmul_rn(fx, p11))));
}

// Colour of the output pixel (u, v); out[3]. Same computation as V0's warpAndBlend.
__device__ __forceinline__ void warpPixel(const WarpParams & P, int u, int v, uint8_t out[3])
{
	const float * hi = P.hi;
	float xa = (float)(u - P.offX), ya = (float)(v - P.offY);
	float wa = 0;
	int ia = (int)xa, ja = (int)ya;
	if (xa >= 0 && ya >= 0 && ia < P.aw && ja < P.ah)
		wa = fminf(fminf(fadd_rn(xa, 1.0f), fsub_rn((float)P.aw, xa)), fminf(fadd_rn(ya, 1.0f), fsub_rn((float)P.ah, ya)));
	float wz = fadd_rn(fadd_rn(fmul_rn(hi[6], xa), fmul_rn(hi[7], ya)), hi[8]);
	float xb = fdiv_rn(fadd_rn(fadd_rn(fmul_rn(hi[0], xa), fmul_rn(hi[1], ya)), hi[2]), wz);
	float yb = fdiv_rn(fadd_rn(fadd_rn(fmul_rn(hi[3], xa), fmul_rn(hi[4], ya)), hi[5]), wz);
	float wb = 0;
	if (wz > 0 && xb >= 0 && yb >= 0 && xb <= (float)(P.bw - 1) && yb <= (float)(P.bh - 1))
		wb = fminf(fminf(fadd_rn(xb, 1.0f), fsub_rn((float)P.bw, xb)), fminf(fadd_rn(yb, 1.0f), fsub_rn((float)P.bh, yb)));
	float sum = fadd_rn(wa, wb);
	if (sum <= 0)
	{
		out[0] = out[1] = out[2] = 0; // outside both images: black
		return;
	}
	for (int ch = 0; ch < 3; ch++)
	{
		float ca = wa > 0 ? (float)__ldg(&P.A[((size_t)ja * P.aw + ia) * 3 + ch]) : 0.0f;
		float cb = wb > 0 ? bilinearDev(P.B, P.bw, P.bh, xb, yb, ch) : 0.0f;
		out[ch] = (uint8_t)fminf(fadd_rn(fdiv_rn(fadd_rn(fmul_rn(wa, ca), fmul_rn(wb, cb)), sum), 0.5f), 255.0f);
	}
}

// ----------------------------------------------------------------------------- V1
__global__ void warpBlendKernel(WarpParams P, uint8_t * __restrict__ pano, long long p0, long long p1)
{
	long long p = p0 + (long long)blockIdx.x * blockDim.x + threadIdx.x;
	if (p >= p1)
		return;
	int u = (int)(p % P.W), v = (int)(p / P.W);
	uint8_t c[3];
	warpPixel(P, u, v, c);
	pano[3 * p] = c[0];
	pano[3 * p + 1] = c[1];
	pano[3 * p + 2] = c[2];
}

// ----------------------------------------------------------------------------- WARP_VEC
#define WARP_VEC_THREADS 128
#define WARP_VEC_PIX (4 * WARP_VEC_THREADS)   // 512 pixels = 1536 bytes = 384 words per block
// p0 must be a multiple of 4 (then 3 * p0 is a multiple of 4: aligned 32-bit stores)
__global__ void warpBlendVecKernel(WarpParams P, uint8_t * __restrict__ pano, long long p0, long long p1)
{
	__shared__ uint32_t sw[3 * WARP_VEC_PIX / 4];
	uint8_t * sb = reinterpret_cast<uint8_t *>(sw);
	long long base = p0 + (long long)blockIdx.x * WARP_VEC_PIX;
	for (int k = 0; k < 4; k++)
	{
		int local = 4 * threadIdx.x + k;
		long long p = base + local;
		uint8_t c[3] = {0, 0, 0};
		if (p < p1)
			warpPixel(P, (int)(p % P.W), (int)(p / P.W), c);
		sb[3 * local] = c[0];
		sb[3 * local + 1] = c[1];
		sb[3 * local + 2] = c[2];
	}
	__syncthreads();
	// Coalesced write-back: consecutive threads write consecutive 32-bit words
	long long byteBase = 3 * base, byteEnd = 3 * p1;
	uint32_t * out = reinterpret_cast<uint32_t *>(pano + byteBase);
	for (int wd = threadIdx.x; wd < 3 * WARP_VEC_PIX / 4; wd += WARP_VEC_THREADS)
	{
		long long b = byteBase + 4LL * wd;
		if (b + 4 <= byteEnd)
			out[wd] = sw[wd];
		else
			for (int k = 0; k < 4 && b + k < byteEnd; k++) // tail of the canvas
				pano[b + k] = sb[4 * wd + k];
	}
}

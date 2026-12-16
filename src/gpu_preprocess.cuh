// =============================================================================
// gpu_preprocess.cuh - Stage 1 on the GPU: grayscale + separable Gaussian blur
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)   (stage owner: Nguyen Hai Dang)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code.
//
// V1 : 3 kernels, one thread per pixel, global memory only
//        rgbToGrayKernel -> blurRowsKernel -> blurColsKernel
// SMEM (optimization "stencil tiles"): 2 kernels with shared-memory tiles and
//        halos, Gaussian weights in constant memory, grayscale fused into the
//        horizontal pass:
//        grayBlurRowsSmemKernel -> blurColsSmemKernel
// All variants perform the same float operations in the same order as V0
// (fadd/fmul = no FMA), so gray and blurred images are identical to V0.
// =============================================================================
#pragma once
#include "gpu_common.cuh"

#define MAX_GAUSS_RADIUS 8
#define TILE_X 32
#define TILE_Y 8

__constant__ float c_gauss[2 * MAX_GAUSS_RADIUS + 1];

// Gray = 0.299 R + 0.587 G + 0.114 B, truncated to 8 bits (same expression as V0)
__device__ __forceinline__ uint8_t grayOf(const uint8_t * p)
{
	float g = fadd_rn(fadd_rn(fmul_rn(0.299f, (float)p[0]), fmul_rn(0.587f, (float)p[1])), fmul_rn(0.114f, (float)p[2]));
	return (uint8_t)g;
}

// ----------------------------------------------------------------------------- V1
// One thread per pixel
__global__ void rgbToGrayKernel(const uint8_t * __restrict__ rgb, uint8_t * __restrict__ gray, int n)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		gray[i] = grayOf(rgb + 3 * (size_t)i);
}

// Horizontal pass: one thread per pixel, 2r+1 reads from global memory, clamped border
__global__ void blurRowsKernel(const uint8_t * __restrict__ gray, float * __restrict__ tmp, int w, int h,
		const float * __restrict__ k, int radius)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= w || y >= h)
		return;
	float s = 0;
	for (int i = -radius; i <= radius; i++)
		s = fadd_rn(s, fmul_rn(k[i + radius], (float)gray[(size_t)y * w + clampDev(x + i, 0, w - 1)]));
	tmp[(size_t)y * w + x] = s;
}

// Vertical pass: one thread per pixel, rounding to 8 bits as in V0
__global__ void blurColsKernel(const float * __restrict__ tmp, uint8_t * __restrict__ blur, int w, int h,
		const float * __restrict__ k, int radius)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= w || y >= h)
		return;
	float s = 0;
	for (int i = -radius; i <= radius; i++)
		s = fadd_rn(s, fmul_rn(k[i + radius], tmp[(size_t)clampDev(y + i, 0, h - 1) * w + x]));
	blur[(size_t)y * w + x] = (uint8_t)fminf(fadd_rn(s, 0.5f), 255.0f);
}

// ----------------------------------------------------------------------------- SMEM
// Fused grayscale + horizontal pass. A block of TILE_X x TILE_Y threads loads its
// row segments plus a halo of `radius` pixels on each side, converts them to gray
// ONCE into shared memory, writes the gray image (needed by FAST) and filters
// from shared memory: 1 global read of 3 bytes per pixel instead of 2r+1 reads.
__global__ void grayBlurRowsSmemKernel(const uint8_t * __restrict__ rgb, uint8_t * __restrict__ gray,
		float * __restrict__ tmp, int w, int h, int radius)
{
	__shared__ uint8_t sg[TILE_Y][TILE_X + 2 * MAX_GAUSS_RADIUS];
	int x0 = blockIdx.x * TILE_X, y = blockIdx.y * TILE_Y + threadIdx.y;
	int tx = threadIdx.x, ty = threadIdx.y;
	if (y < h)
	{
		const uint8_t * row = rgb + (size_t)y * w * 3;
		for (int i = tx; i < TILE_X + 2 * radius; i += TILE_X)
		{
			int gx = clampDev(x0 - radius + i, 0, w - 1); // clamped border = nearest pixel, as in V0
			uint8_t g = grayOf(row + 3 * gx);
			sg[ty][i] = g;
			int cx = x0 - radius + i;
			if (i >= radius && i < radius + TILE_X && cx < w)
				gray[(size_t)y * w + cx] = g;
		}
	}
	__syncthreads();
	int x = x0 + tx;
	if (x >= w || y >= h)
		return;
	float s = 0;
	for (int i = -radius; i <= radius; i++)
		s = fadd_rn(s, fmul_rn(c_gauss[i + radius], (float)sg[ty][tx + radius + i]));
	tmp[(size_t)y * w + x] = s;
}

// Vertical pass with a shared-memory tile of (TILE_Y + 2r) rows x TILE_X columns
__global__ void blurColsSmemKernel(const float * __restrict__ tmp, uint8_t * __restrict__ blur, int w, int h,
		int radius)
{
	__shared__ float st[TILE_Y + 2 * MAX_GAUSS_RADIUS][TILE_X];
	int x = blockIdx.x * TILE_X + threadIdx.x, y0 = blockIdx.y * TILE_Y;
	int tx = threadIdx.x, ty = threadIdx.y;
	for (int r = ty; r < TILE_Y + 2 * radius; r += TILE_Y)
	{
		int gy = clampDev(y0 - radius + r, 0, h - 1);
		st[r][tx] = x < w ? tmp[(size_t)gy * w + x] : 0.0f;
	}
	__syncthreads();
	int y = y0 + ty;
	if (x >= w || y >= h)
		return;
	float s = 0;
	for (int i = -radius; i <= radius; i++)
		s = fadd_rn(s, fmul_rn(c_gauss[i + radius], st[ty + radius + i][tx]));
	blur[(size_t)y * w + x] = (uint8_t)fminf(fadd_rn(s, 0.5f), 255.0f);
}

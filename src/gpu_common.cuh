// =============================================================================
// gpu_common.cuh - Shared helpers of the CUDA versions:
//   - IEEE-exact arithmetic helpers (no FMA contraction), so that the GPU
//     computes exactly the same values as V0 on the CPU,
//   - device buffers that are allocated once and reused between runs,
//   - per-stage timing with CUDA events (StageClock),
//   - per-kernel profiling (KLAUNCH macro, --profile).
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code.
// =============================================================================
#pragma once
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include "common.h"
#include "cuda_utils.cuh"

// ----------------------------------------------------------------------------- exact arithmetic
// nvcc contracts a * b + c into one fused multiply-add (FMA), which rounds once
// instead of twice. The result is (slightly) different from the CPU (x86-64 -O2
// does not use FMA), and a difference of one unit in the last place can change
// a gray level, a BRIEF bit or a RANSAC inlier decision. The _rn intrinsics are
// never contracted: with them, every operation is performed exactly as in V0, in
// the same order, so the GPU results are identical to V0 bit for bit.
__device__ __forceinline__ float  fadd_rn(float a, float b)   { return __fadd_rn(a, b); }
__device__ __forceinline__ float  fsub_rn(float a, float b)   { return __fsub_rn(a, b); }
__device__ __forceinline__ float  fmul_rn(float a, float b)   { return __fmul_rn(a, b); }
__device__ __forceinline__ float  fdiv_rn(float a, float b)   { return __fdiv_rn(a, b); }
__device__ __forceinline__ double dadd_rn(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double dsub_rn(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ double dmul_rn(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double ddiv_rn(double a, double b) { return __ddiv_rn(a, b); }

__device__ __forceinline__ int clampDev(int v, int lo, int hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

// ----------------------------------------------------------------------------- device buffers
// Grow-only device buffer: allocated in the warm-up run, reused by the timed runs.
template <class T>
struct DevBuf {
	T * p = nullptr;
	size_t cap = 0;
	void ensure(size_t n)
	{
		if (n <= cap)
			return;
		if (p)
			CHECK(cudaFree(p));
		CHECK(cudaMalloc(&p, (n ? n : 1) * sizeof(T)));
		cap = n;
	}
};

// ----------------------------------------------------------------------------- per-kernel profiling
struct KernelProfiler {
	bool on = false;
	struct Rec { const char * name; cudaEvent_t a, b; };
	std::vector<Rec> recs;
	std::vector<cudaEvent_t> pool;
	size_t used = 0;
	cudaEvent_t get()
	{
		if (used == pool.size())
		{
			cudaEvent_t e;
			CHECK(cudaEventCreate(&e));
			pool.push_back(e);
		}
		return pool[used++];
	}
	void reset() { recs.clear(); used = 0; }
};
extern KernelProfiler g_prof;

// Launch a kernel; with --profile, record a CUDA event before and after it.
#ifndef KLAUNCH
#define KLAUNCH(name, grid, block, shmem, stream, kernel, ...)                     \
	do {                                                                           \
		cudaEvent_t _ka = 0, _kb = 0;                                              \
		if (g_prof.on) { _ka = g_prof.get(); CHECK(cudaEventRecord(_ka, stream)); } \
		kernel<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__);              \
		CHECK(cudaGetLastError());                                                 \
		if (g_prof.on) {                                                           \
			_kb = g_prof.get(); CHECK(cudaEventRecord(_kb, stream));               \
			g_prof.recs.push_back({name, _ka, _kb});                               \
		}                                                                          \
	} while (0)
#endif

// ----------------------------------------------------------------------------- per-stage timing
// A "segment" is a pair of CUDA events (possibly on different streams) that
// brackets a piece of work of one category: one of the 6 stages, H2D or D2H.
// The time of a category is the sum of its segments. Events are recorded in the
// stream order, so the elapsed time between two events is the GPU-timeline time
// between them; work done by the host in between (e.g. generating the RANSAC
// samples) is included, as in V0.
enum { CAT_H2D = NUM_STAGES, CAT_D2H = NUM_STAGES + 1, NUM_CATS = NUM_STAGES + 2 };

struct StageClock {
	struct Seg { int cat; cudaEvent_t a, b; int stream; };
	std::vector<Seg> segs;
	std::vector<cudaEvent_t> pool;
	size_t used = 0;
	cudaEvent_t mark(cudaStream_t s)
	{
		if (used == pool.size())
		{
			cudaEvent_t e;
			CHECK(cudaEventCreate(&e));
			pool.push_back(e);
		}
		cudaEvent_t e = pool[used++];
		CHECK(cudaEventRecord(e, s));
		return e;
	}
	cudaEvent_t begin = nullptr; // first event of the run (origin of the timeline)
	void add(int cat, cudaEvent_t a, cudaEvent_t b, int stream = 0) { segs.push_back({cat, a, b, stream}); }
	void reset() { segs.clear(); used = 0; begin = nullptr; }
	// Timeline of the run (JSON list): category, stream, start and end in ms from `begin`
	void printTimeline(FILE * f) const
	{
		static const char * names[NUM_CATS] = {"1_preprocess", "2_detect", "3_describe", "4_match",
			"5_homography", "6_warp_blend", "H2D", "D2H"};
		fprintf(f, "[");
		for (size_t i = 0; i < segs.size(); i++)
		{
			float t0 = 0, t1 = 0;
			CHECK(cudaEventElapsedTime(&t0, begin, segs[i].a));
			CHECK(cudaEventElapsedTime(&t1, begin, segs[i].b));
			fprintf(f, "%s{\"cat\": \"%s\", \"stream\": %d, \"start\": %.5f, \"end\": %.5f}", i ? ", " : "",
					names[segs[i].cat], segs[i].stream, t0, t1);
		}
		fprintf(f, "]");
	}
	// Must be called after the work is finished (synchronized)
	void accumulate(StageTimes & t) const
	{
		for (const Seg & s : segs)
		{
			float ms = 0;
			CHECK(cudaEventElapsedTime(&ms, s.a, s.b));
			if (s.cat < NUM_STAGES) t.ms[s.cat] += ms;
			else if (s.cat == CAT_H2D) t.h2dMs += ms;
			else t.d2hMs += ms;
		}
	}
};

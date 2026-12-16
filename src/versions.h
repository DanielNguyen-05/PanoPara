// =============================================================================
// versions.h - Interface shared by all versions of the stitching pipeline
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)
// Written by the team. No external code.
//
// Every version has the same signature: it receives the two RGB images and the
// parameters, runs the 6 stages, fills the result (panorama, homography,
// statistics) and the time of each stage. main.cu selects the version with
// --version N, so every version runs on exactly the same input.
//
//   V0          sequential C++ (v0_orb.cpp)
//   V1          basic CUDA: every stage on the GPU, straightforward kernels
//   V2, V3, ... optimized CUDA versions; each one adds ONE optimization to the
//               previous version (the list is in gpu_pipeline.cu, OPT_ORDER)
// =============================================================================
#pragma once
#include <vector>
#include "common.h"

typedef void (*StitchFunction)(const ImageRGB & imgA, const ImageRGB & imgB,
		const Params & params, StitchResult & result);

// V0: sequential, single-threaded C++ (v0_orb.cpp)
void stitchV0(const ImageRGB & imgA, const ImageRGB & imgB,
		const Params & params, StitchResult & result);

// V1, V2, ...: CUDA versions (gpu_pipeline.cu). version >= 1.
void stitchGpu(int version, const ImageRGB & imgA, const ImageRGB & imgB,
		const Params & params, StitchResult & result);
int numGpuVersions();                      // number of CUDA versions (V1 .. V<n>)
const char * versionDescription(int version); // one line, e.g. "V2 = V1 + pinned host memory"

// Exploration (--opts a,b,c): the CUDA version runs V1 + exactly these optimizations
// (keys: pinned, streams, refine, ransacwarp, ransachybrid, detectscan, matchwarp,
// warpvec, smem; or none).
bool gpuSetOptions(const char * list);

// Per-kernel profiling of the CUDA versions (--profile): CUDA events around
// every kernel launch, accumulated by kernel name.
void gpuProfileEnable(bool on);
void gpuProfilePrint(FILE * f, bool json);
// Timeline (stage / transfer segments per stream) of the last run of a CUDA version, as JSON
void gpuTimelinePrint(FILE * f);

// Helpers implemented in v0_orb.cpp and reused by every version (host side)
void makeGaussianKernel(float sigma, int radius, std::vector<float> & kernel);
void makeBriefPattern(unsigned seed, int8_t pattern[256 * 4]);
void makeOrientationUmax(int radius, std::vector<int> & umax);
void makeRansacSamples(unsigned seed, int iters, int n, std::vector<int> & samples);
float ransacThreshold(const Params & params, int widthA);
void applyHomography(const double H[9], double x, double y, double & outX, double & outY);
bool invertHomography(const double H[9], double Hinv[9]);

// Canvas of the panorama (stage 6, host side): bounding box of A and of B
// mapped by H, offset of A, and H^-1 in float for the inverse warping.
struct Canvas {
	int width = 0, height = 0;
	int offX = 0, offY = 0;
	float hinv[9];
};
bool computeCanvas(const ImageRGB & A, const ImageRGB & B, const double H[9],
		const Params & params, Canvas & canvas, std::string & message);

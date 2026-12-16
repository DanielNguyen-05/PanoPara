// =============================================================================
// gpu_pipeline.cu - The CUDA versions V1, V2, ... of the stitching pipeline
// CSC14120 Parallel Programming - Final Project - Group 09
// Authors: Le Nhat Khoi (23127004), Nguyen Hoang Gia Bao (23127157),
//          Nguyen Hai Dang (23127165)
// Written by the team (with the help of an AI assistant, see the notebook's AI
// usage declaration). No external code.
//
// V1 is the basic CUDA version: every stage on the GPU with straightforward
// kernels (one thread per pixel, keypoint, match or hypothesis, global memory),
// all intermediate data stays on the device; only the images, a few parameters
// and counts, and the panorama cross PCIe.
//
// Each optimized version adds ONE optimization to the previous one, in the
// order of OPT_ORDER below (the order follows the profiling of the previous
// version, see the notebook):
//   OPT_PINNED      page-locked (pinned) host buffers + asynchronous copies
//   OPT_STREAMS     two CUDA streams: image B is uploaded and processed (stages
//                   1-3) while image A is processed; stage 6 in 4 strips so the
//                   copy of strip k overlaps the warping of strip k+1
//   OPT_MATCH_WARP  matching: one warp per descriptor of A + warp shuffles
//   OPT_WARP_VEC    warping: 4 pixels per thread, coalesced 32-bit stores
//   OPT_SMEM        stencils (blur, FAST) on shared-memory tiles with halos,
//                   grayscale fused into the horizontal blur, Gaussian weights
//                   and BRIEF pattern in constant memory
//   OPT_RANSAC_WARP RANSAC: one warp per hypothesis + warp-shuffle reduction
//   OPT_DETECT_SCAN top-K threshold found by a parallel prefix sum over the
//                   score histogram (one block) instead of a serial loop
//   OPT_REFINE      refinement: all per-inlier work in parallel (ordered compaction
//                   by a block scan, distances, normalized coordinates); only the
//                   order-sensitive sums stay sequential, on contiguous arrays
//   OPT_RANSAC_HYBRID RANSAC: each thread solves one hypothesis (32 different solves
//                   per warp instruction), then whole warps count the inliers; it
//                   replaces OPT_RANSAC_WARP, which was slower (see the notebook)
// OPT_WARP_VEC and OPT_SMEM were measured (notebook, "ideas we did not keep") and
// are not part of any version: they made the program slower on the T4.
// Every version produces the same keypoints, descriptors, matches, homography
// and panorama as V0 (checked with --verify).
// =============================================================================
#include <chrono>
#include <algorithm>
#include <map>
#include "versions.h"
#include "gpu_common.cuh"
#include "gpu_preprocess.cuh"
#include "gpu_detect.cuh"
#include "gpu_describe_match.cuh"
#include "gpu_homography.cuh"
#include "gpu_warp.cuh"

KernelProfiler g_prof;

// ----------------------------------------------------------------------------- versions
enum Opt { OPT_PINNED, OPT_STREAMS, OPT_MATCH_WARP, OPT_WARP_VEC, OPT_SMEM, OPT_RANSAC_WARP, OPT_DETECT_SCAN,
	OPT_REFINE, OPT_RANSAC_HYBRID, NUM_OPTS };

static const char * const OPT_KEY[NUM_OPTS] = {"pinned", "streams", "matchwarp", "warpvec", "smem", "ransacwarp", "detectscan",
	"refine", "ransachybrid"};

static const char * const OPT_DESC[NUM_OPTS] = {
	"pinned host memory + async copies",
	"2 CUDA streams (A/B overlap, warp/D2H pipelined in strips)",
	"matching: one warp per descriptor + warp shuffles",
	"warping: 4 pixels per thread + coalesced 32-bit stores",
	"stencils on shared-memory tiles + constant memory + gray/blur fusion",
	"RANSAC: one warp per hypothesis + warp-shuffle reduction",
	"top-K threshold: parallel prefix sum over the score histogram",
	"refinement: parallel per-inlier work, ordered compaction, contiguous sequential sums",
	"RANSAC: solve per thread, count per warp (replaces one warp per hypothesis)",
};

// V2 = V1 + OPT_ORDER[0], V3 = V2 + OPT_ORDER[1], ...
static const int OPT_ORDER[] = {OPT_PINNED, OPT_STREAMS, OPT_REFINE, OPT_RANSAC_WARP, OPT_RANSAC_HYBRID, OPT_DETECT_SCAN,
	OPT_MATCH_WARP};
static const int NUM_OPT_VERSIONS = sizeof(OPT_ORDER) / sizeof(OPT_ORDER[0]);

struct GpuConfig {
	bool on[NUM_OPTS] = {false};
};

static GpuConfig configOf(int version)
{
	GpuConfig c;
	for (int k = 0; k < version - 1 && k < NUM_OPT_VERSIONS; k++)
		c.on[OPT_ORDER[k]] = true;
	return c;
}

int numGpuVersions() { return 1 + NUM_OPT_VERSIONS; }

// Exploration only (--opts a,b,c): V1 + an arbitrary set of optimizations, used in
// the notebook to measure each optimization alone before fixing OPT_ORDER.
static bool g_override = false;
static GpuConfig g_overrideCfg;
bool gpuSetOptions(const char * list)
{
	g_override = true;
	std::string l = std::string(",") + list + ",";
	int found = 0;
	for (int k = 0; k < NUM_OPTS; k++)
		if (l.find(std::string(",") + OPT_KEY[k] + ",") != std::string::npos) { g_overrideCfg.on[k] = true; found++; }
	int commas = 0;
	for (char c : std::string(list)) commas += c == ',';
	return found == commas + 1 || std::string(list) == "none";
}

const char * versionDescription(int version)
{
	static std::string s;
	if (version == 0) return "sequential C++, single thread";
	if (version == 1) return "basic CUDA: every stage on the GPU, straightforward kernels, global memory";
	s = "V" + std::to_string(version - 1) + " + " + OPT_DESC[OPT_ORDER[version - 2]];
	return s.c_str();
}

// ----------------------------------------------------------------------------- profiling
void gpuProfileEnable(bool on)
{
	g_prof.on = on;
	if (on)
		g_prof.reset(); // the records are kept after the profiled run, for gpuProfilePrint
}

void gpuProfilePrint(FILE * f, bool json)
{
	std::vector<std::string> order;
	std::map<std::string, std::pair<int, double>> agg;
	double total = 0;
	for (const KernelProfiler::Rec & r : g_prof.recs)
	{
		float ms = 0;
		CHECK(cudaEventElapsedTime(&ms, r.a, r.b));
		if (!agg.count(r.name)) order.push_back(r.name);
		agg[r.name].first++;
		agg[r.name].second += ms;
		total += ms;
	}
	std::sort(order.begin(), order.end(), [&](const std::string & a, const std::string & b) {
		return agg[a].second > agg[b].second; });
	if (json)
	{
		fprintf(f, "[");
		for (size_t i = 0; i < order.size(); i++)
			fprintf(f, "%s{\"name\": \"%s\", \"calls\": %d, \"ms\": %.5f}", i ? ", " : "", order[i].c_str(),
					agg[order[i]].first, agg[order[i]].second);
		fprintf(f, "]");
		return;
	}
	fprintf(f, "%-26s %6s %12s %8s\n", "kernel", "calls", "time (ms)", "% kern");
	for (const std::string & n : order)
		fprintf(f, "%-26s %6d %12.4f %7.1f%%\n", n.c_str(), agg[n].first, agg[n].second,
				total > 0 ? 100.0 * agg[n].second / total : 0.0);
	fprintf(f, "%-26s %6s %12.4f\n", "all kernels", "", total);
}

// ----------------------------------------------------------------------------- workspace
struct ImageBufs {
	DevBuf<uint8_t> rgb, gray, blur;
	DevBuf<float> tmp, score;
	DevBuf<int> cand, candScore, tie, sel, counters, hist;
	DevBuf<Keypoint> kp;
	DevBuf<Descriptor> desc;
};

struct HostReg {
	const void * p = nullptr;
	size_t n = 0;
};

struct Workspace {
	bool init = false;
	cudaStream_t s[2];
	ImageBufs img[2];
	DevBuf<float> gauss;
	DevBuf<int8_t> pattern;
	DevBuf<int> umax;
	DevBuf<int> bestIdx, bestDist, valid, matchCount;
	DevBuf<Match> matches;
	DevBuf<float> corr;
	DevBuf<int> samples, idxList, info;
	DevBuf<double> hyps, Hout;
	DevBuf<unsigned long long> bestKey;
	DevBuf<uint8_t> mask, mask2, pano;
	DevBuf<float> refWork;    // OPT_REFINE scratch: compacted inliers (4 x K floats)
	DevBuf<double> refDWork;  // OPT_REFINE scratch: per-inlier values (10 x K doubles)
	int * hSmall = nullptr;    // pinned: small device -> host results (counts, info)
	double * hH = nullptr;     // pinned: homography
	HostReg regA, regB, regPano;
	StageClock clk;
};
static Workspace ws;

// Page-lock an existing host buffer once (cudaHostRegister); it stays registered
// for the next runs. Registration is a one-time cost paid in the warm-up run.
static void ensureRegistered(HostReg & r, const void * p, size_t n)
{
	if (r.p == p && r.n == n)
		return;
	if (r.p)
	{
		cudaHostUnregister(const_cast<void *>(r.p));
		cudaGetLastError();
	}
	cudaError_t e = cudaHostRegister(const_cast<void *>(p), n, cudaHostRegisterDefault);
	if (e == cudaErrorHostMemoryAlreadyRegistered)
		cudaGetLastError(); // already page-locked: fine
	else
		CHECK(e);
	r.p = p;
	r.n = n;
}

static inline unsigned divUp(long long a, long long b) { return (unsigned)((a + b - 1) / b); }

typedef std::chrono::high_resolution_clock Clock;
static double msSince(Clock::time_point t0)
{
	return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ----------------------------------------------------------------------------- pipeline
static void runPipeline(const GpuConfig & cfg, const ImageRGB & A, const ImageRGB & B, const Params & prm,
		StitchResult & res)
{
	const bool streams = cfg.on[OPT_STREAMS];
	const bool pinned = cfg.on[OPT_PINNED] || streams; // asynchronous overlap needs page-locked memory
	const bool smem = cfg.on[OPT_SMEM];
	const bool matchWarp = cfg.on[OPT_MATCH_WARP];
	const bool warpVec = cfg.on[OPT_WARP_VEC];
	const bool ransacWarp = cfg.on[OPT_RANSAC_WARP];
	const bool detectScan = cfg.on[OPT_DETECT_SCAN];
	const bool refineFast = cfg.on[OPT_REFINE];
	const bool ransacHybrid = cfg.on[OPT_RANSAC_HYBRID];
	const int K = prm.maxKeypoints, R = prm.gaussRadius, OR = prm.orientRadius;
	if (R > MAX_GAUSS_RADIUS || OR > MAX_ORIENT_RADIUS)
	{
		fprintf(stderr, "Gaussian or orientation radius too large for the CUDA versions\n");
		exit(EXIT_FAILURE);
	}

	// ---- Reset the result (it is reused between runs)
	res.times = StageTimes();
	res.ok = false;
	res.message.clear();
	res.offsetX = res.offsetY = 0;
	res.numInliers = 0;
	for (int i = 0; i < 9; i++) res.H[i] = (i % 4 == 0);

	// ---- One-time initialization (warm-up run)
	if (!ws.init)
	{
		CHECK(cudaStreamCreateWithFlags(&ws.s[0], cudaStreamNonBlocking));
		CHECK(cudaStreamCreateWithFlags(&ws.s[1], cudaStreamNonBlocking));
		CHECK(cudaMallocHost(&ws.hSmall, 16 * sizeof(int)));
		CHECK(cudaMallocHost(&ws.hH, 9 * sizeof(double)));
		ws.init = true;
	}
	const ImageRGB * img[2] = {&A, &B};
	for (int k = 0; k < 2; k++)
	{
		ImageBufs & b = ws.img[k];
		size_t np = (size_t)img[k]->width * img[k]->height;
		size_t cap = (size_t)((img[k]->width + 1) / 2) * ((img[k]->height + 1) / 2); // max number of 3x3 maxima
		b.rgb.ensure(3 * np); b.gray.ensure(np); b.blur.ensure(np); b.tmp.ensure(np); b.score.ensure(np);
		b.cand.ensure(cap); b.candScore.ensure(cap); b.tie.ensure(cap); b.sel.ensure(K);
		b.counters.ensure(CNT_SIZE); b.hist.ensure(SCORE_BINS); b.kp.ensure(K); b.desc.ensure(K);
	}
	ws.gauss.ensure(2 * R + 1); ws.pattern.ensure(1024); ws.umax.ensure(OR + 1);
	ws.bestIdx.ensure(K); ws.bestDist.ensure(K); ws.valid.ensure(K); ws.matchCount.ensure(1); ws.matches.ensure(K);
	ws.corr.ensure(4 * (size_t)K); ws.samples.ensure(4 * (size_t)prm.ransacIters); ws.idxList.ensure(K);
	ws.info.ensure(2); ws.hyps.ensure(9 * (size_t)prm.ransacIters); ws.Hout.ensure(9); ws.bestKey.ensure(1);
	ws.mask.ensure(K); ws.mask2.ensure(K);
	ws.refWork.ensure(4 * (size_t)K); ws.refDWork.ensure(10 * (size_t)K);
	if (pinned)
	{
		ensureRegistered(ws.regA, A.data.data(), A.data.size());
		ensureRegistered(ws.regB, B.data.data(), B.data.size());
	}
	int * hSmall = ws.hSmall;
	double * hH = ws.hH;
	int pageableSmall[16];
	double pageableH[9];
	if (!pinned) { hSmall = pageableSmall; hH = pageableH; }

	StageClock & clk = ws.clk;
	clk.reset();
	cudaStream_t s0 = ws.s[0], s1 = streams ? ws.s[1] : ws.s[0];
	cudaStream_t sImg[2] = {s0, s1};
	cudaEvent_t a, e;

	cudaEvent_t evBegin = clk.mark(s0);
	clk.begin = evBegin;
	if (streams) CHECK(cudaStreamWaitEvent(s1, evBegin, 0));

	// ---- Host setup shared with V0: Gaussian weights, BRIEF pattern, orientation table
	Clock::time_point h0 = Clock::now();
	std::vector<float> gk;
	makeGaussianKernel(prm.gaussSigma, R, gk);
	int8_t pattern[256 * 4];
	makeBriefPattern(prm.briefSeed, pattern);
	std::vector<int> umax;
	makeOrientationUmax(OR, umax);
	res.times.hostSetupMs += msSince(h0);

	// ---- Parameters to the device: global memory (V1) or constant memory (SMEM)
	a = clk.mark(s0);
	if (smem)
	{
		CHECK(cudaMemcpyToSymbolAsync(c_gauss, gk.data(), gk.size() * sizeof(float), 0, cudaMemcpyHostToDevice, s0));
		CHECK(cudaMemcpyToSymbolAsync(c_pattern, pattern, sizeof(pattern), 0, cudaMemcpyHostToDevice, s0));
		CHECK(cudaMemcpyToSymbolAsync(c_umax, umax.data(), umax.size() * sizeof(int), 0, cudaMemcpyHostToDevice, s0));
	}
	else
	{
		CHECK(cudaMemcpyAsync(ws.gauss.p, gk.data(), gk.size() * sizeof(float), cudaMemcpyHostToDevice, s0));
		CHECK(cudaMemcpyAsync(ws.pattern.p, pattern, sizeof(pattern), cudaMemcpyHostToDevice, s0));
		CHECK(cudaMemcpyAsync(ws.umax.p, umax.data(), umax.size() * sizeof(int), cudaMemcpyHostToDevice, s0));
	}
	e = clk.mark(s0);
	clk.add(CAT_H2D, a, e);
	if (streams) CHECK(cudaStreamWaitEvent(s1, e, 0));

	// ---- Stages 1-3 for each image (image A on stream 0, image B on stream 1 with OPT_STREAMS)
	for (int k = 0; k < 2; k++)
	{
		cudaStream_t s = sImg[k];
		int si = streams ? k : 0; // stream index (timeline)
		ImageBufs & b = ws.img[k];
		const ImageRGB & I = *img[k];
		int w = I.width, h = I.height;
		size_t np = (size_t)w * h, cap = (size_t)((w + 1) / 2) * ((h + 1) / 2);
		dim3 blk2(TILE_X, TILE_Y), grd2(divUp(w, TILE_X), divUp(h, TILE_Y));

		a = clk.mark(s);
		CHECK(cudaMemcpyAsync(b.rgb.p, I.data.data(), 3 * np, cudaMemcpyHostToDevice, s));
		clk.add(CAT_H2D, a, clk.mark(s), si);

		// Stage 1: grayscale + Gaussian blur
		a = clk.mark(s);
		if (smem)
		{
			KLAUNCH("1 grayBlurRowsSmem", grd2, blk2, 0, s, grayBlurRowsSmemKernel, b.rgb.p, b.gray.p, b.tmp.p, w, h, R);
			KLAUNCH("1 blurColsSmem", grd2, blk2, 0, s, blurColsSmemKernel, b.tmp.p, b.blur.p, w, h, R);
		}
		else
		{
			KLAUNCH("1 rgbToGray", divUp(np, 256), 256, 0, s, rgbToGrayKernel, b.rgb.p, b.gray.p, (int)np);
			KLAUNCH("1 blurRows", grd2, blk2, 0, s, blurRowsKernel, b.gray.p, b.tmp.p, w, h, ws.gauss.p, R);
			KLAUNCH("1 blurCols", grd2, blk2, 0, s, blurColsKernel, b.tmp.p, b.blur.p, w, h, ws.gauss.p, R);
		}
		clk.add(STAGE_PREPROCESS, a, clk.mark(s), si);

		// Stage 2: FAST + NMS + top-K (counts stay on the device)
		a = clk.mark(s);
		CHECK(cudaMemsetAsync(b.counters.p, 0, CNT_SIZE * sizeof(int), s));
		CHECK(cudaMemsetAsync(b.hist.p, 0, SCORE_BINS * sizeof(int), s));
		if (smem)
			KLAUNCH("2 fastScoreSmem", grd2, blk2, 0, s, fastScoreSmemKernel, b.gray.p, b.score.p, w, h, prm.border, prm.fastThreshold);
		else
			KLAUNCH("2 fastScore", grd2, blk2, 0, s, fastScoreKernel, b.gray.p, b.score.p, w, h, prm.border, prm.fastThreshold);
		KLAUNCH("2 nms", grd2, blk2, 0, s, nmsKernel, b.score.p, w, h, prm.border, b.cand.p, b.candScore.p, b.counters.p, b.hist.p);
		if (detectScan)
			KLAUNCH("2 thresholdScan", 1, SCAN_THREADS, 0, s, thresholdScanKernel, b.hist.p, b.counters.p, K);
		else
			KLAUNCH("2 threshold", 1, 1, 0, s, thresholdKernel, b.hist.p, b.counters.p, K);
		KLAUNCH("2 select", divUp(cap, 256), 256, 0, s, selectKernel, b.candScore.p, b.counters.p, b.sel.p, b.tie.p);
		KLAUNCH("2 tieRank", divUp(cap, 256), 256, 0, s, tieRankKernel, b.cand.p, b.tie.p, b.counters.p, b.sel.p);
		KLAUNCH("2 sortKeypoints", divUp(K, 128), 128, 0, s, sortKeypointsKernel, b.cand.p, b.candScore.p, b.sel.p, b.counters.p, w, b.kp.p);
		clk.add(STAGE_DETECT, a, clk.mark(s), si);

		// Stage 3: orientation + rotated BRIEF
		a = clk.mark(s);
		if (smem)
			KLAUNCH("3 describe(const)", divUp(K, 128), 128, 0, s, describeKernel<true>, b.blur.p, w, b.kp.p, b.counters.p, ws.pattern.p, ws.umax.p, OR, b.desc.p);
		else
			KLAUNCH("3 describe", divUp(K, 128), 128, 0, s, describeKernel<false>, b.blur.p, w, b.kp.p, b.counters.p, ws.pattern.p, ws.umax.p, OR, b.desc.p);
		clk.add(STAGE_DESCRIBE, a, clk.mark(s), si);
	}
	if (streams)
	{
		e = clk.mark(s1);
		CHECK(cudaStreamWaitEvent(s0, e, 0)); // stage 4 needs both images
	}

	// ---- Stage 4: matching A -> B
	ImageBufs & bA = ws.img[0], & bB = ws.img[1];
	a = clk.mark(s0);
	CHECK(cudaMemsetAsync(ws.matchCount.p, 0, sizeof(int), s0));
	if (matchWarp)
		KLAUNCH("4 matchWarp", divUp(32LL * K, 256), 256, 0, s0, matchWarpKernel, bA.desc.p, bB.desc.p, bA.counters.p, bB.counters.p,
				prm.ratio, prm.maxHamming, ws.bestIdx.p, ws.bestDist.p, ws.valid.p);
	else
		KLAUNCH("4 match", divUp(K, 128), 128, 0, s0, matchKernel, bA.desc.p, bB.desc.p, bA.counters.p, bB.counters.p,
				prm.ratio, prm.maxHamming, ws.bestIdx.p, ws.bestDist.p, ws.valid.p);
	KLAUNCH("4 compactMatches", divUp(K, 128), 128, 0, s0, compactMatchesKernel, ws.valid.p, ws.bestIdx.p, ws.bestDist.p,
			bA.counters.p, ws.matches.p, ws.matchCount.p);
	clk.add(STAGE_MATCH, a, clk.mark(s0));
	a = clk.mark(s0);
	CHECK(cudaMemcpyAsync(hSmall, ws.matchCount.p, sizeof(int), cudaMemcpyDeviceToHost, s0));
	clk.add(CAT_D2H, a, clk.mark(s0));
	CHECK(cudaStreamSynchronize(s0));
	int n = hSmall[0];

	// ---- Stage 5: homography B -> A
	float thr = ransacThreshold(prm, A.width);
	double thr2 = (double)thr * thr;
	bool okH = false;
	if (n >= 4)
	{
		a = clk.mark(s0);
		h0 = Clock::now();
		std::vector<int> samples;
		makeRansacSamples(prm.ransacSeed, prm.ransacIters, n, samples); // same hypotheses as V0
		res.times.hostSetupMs += msSince(h0);
		clk.add(STAGE_HOMOGRAPHY, a, clk.mark(s0));

		a = clk.mark(s0);
		CHECK(cudaMemcpyAsync(ws.samples.p, samples.data(), samples.size() * sizeof(int), cudaMemcpyHostToDevice, s0));
		clk.add(CAT_H2D, a, clk.mark(s0));

		a = clk.mark(s0);
		float * sx = ws.corr.p, * sy = sx + K, * dx = sy + K, * dy = dx + K;
		CHECK(cudaMemsetAsync(ws.bestKey.p, 0, sizeof(unsigned long long), s0));
		KLAUNCH("5 buildCorr", divUp(n, 128), 128, 0, s0, buildCorrKernel, bA.kp.p, bB.kp.p, ws.matches.p, n, sx, sy, dx, dy);
		if (ransacHybrid)
			KLAUNCH("5 ransacHybrid", divUp(prm.ransacIters, HYB_HYPS), HYB_THREADS, 0, s0, ransacHybridKernel, sx, sy, dx, dy, n,
					ws.samples.p, prm.ransacIters, thr2, ws.hyps.p, ws.bestKey.p);
		else if (ransacWarp)
			KLAUNCH("5 ransacWarp", divUp(32LL * prm.ransacIters, 128), 128, 0, s0, ransacWarpKernel, sx, sy, dx, dy, n,
					ws.samples.p, prm.ransacIters, thr2, ws.hyps.p, ws.bestKey.p);
		else
			KLAUNCH("5 ransac", divUp(prm.ransacIters, 64), 64, 0, s0, ransacKernel, sx, sy, dx, dy, n,
					ws.samples.p, prm.ransacIters, thr2, ws.hyps.p, ws.bestKey.p);
		if (refineFast)
			KLAUNCH("5 refineFast", 1, REFINE_FAST_THREADS, 0, s0, refineFastKernel, sx, sy, dx, dy, n, ws.hyps.p, ws.bestKey.p, thr2,
					prm.refineIters, prm.minInliers, ws.mask.p, ws.mask2.p, ws.refWork.p, ws.refDWork.p, K, ws.Hout.p, ws.info.p);
		else
			KLAUNCH("5 refine", 1, REFINE_THREADS, 0, s0, refineKernel, sx, sy, dx, dy, n, ws.hyps.p, ws.bestKey.p, thr2,
					prm.refineIters, prm.minInliers, ws.mask.p, ws.mask2.p, ws.idxList.p, ws.Hout.p, ws.info.p);
		clk.add(STAGE_HOMOGRAPHY, a, clk.mark(s0));

		a = clk.mark(s0);
		CHECK(cudaMemcpyAsync(hH, ws.Hout.p, 9 * sizeof(double), cudaMemcpyDeviceToHost, s0));
		CHECK(cudaMemcpyAsync(hSmall, ws.info.p, 2 * sizeof(int), cudaMemcpyDeviceToHost, s0));
		clk.add(CAT_D2H, a, clk.mark(s0));
		CHECK(cudaStreamSynchronize(s0));
		for (int i = 0; i < 9; i++) res.H[i] = hH[i];
		res.numInliers = hSmall[0];
		okH = hSmall[1] != 0;
	}

	// ---- Stage 6: warping + blending
	bool okW = false;
	if (okH)
	{
		a = clk.mark(s0);
		Canvas cv;
		okW = computeCanvas(A, B, res.H, prm, cv, res.message); // host, 9 numbers (as V0)
		if (okW)
		{
			long long np = (long long)cv.width * cv.height;
			ws.pano.ensure(3 * (size_t)np);
			res.panorama.width = cv.width;
			res.panorama.height = cv.height;
			res.panorama.data.resize(3 * (size_t)np); // no reallocation after the warm-up run
			res.offsetX = cv.offX;
			res.offsetY = cv.offY;
			if (pinned)
				ensureRegistered(ws.regPano, res.panorama.data.data(), res.panorama.data.size());
			WarpParams P;
			P.A = ws.img[0].rgb.p; P.aw = A.width; P.ah = A.height;
			P.B = ws.img[1].rgb.p; P.bw = B.width; P.bh = B.height;
			P.W = cv.width; P.H = cv.height; P.offX = cv.offX; P.offY = cv.offY;
			for (int i = 0; i < 9; i++) P.hi[i] = cv.hinv[i];
			uint8_t * hostPano = res.panorama.data.data();

			int strips = streams ? 4 : 1;
			long long step = divUp(divUp(np, strips), WARP_VEC_PIX) * (long long)WARP_VEC_PIX; // multiple of 512
			if (streams)
			{
				clk.add(STAGE_WARP, a, e = clk.mark(s0)); // host part (canvas)
				CHECK(cudaStreamWaitEvent(s1, e, 0));
			}
			for (int k = 0; k < strips; k++)
			{
				long long q0 = k * step, q1 = std::min(np, q0 + step);
				if (q0 >= q1)
					break;
				cudaStream_t s = streams ? ws.s[k % 2] : s0;
				int si = streams ? k % 2 : 0;
				if (streams)
					a = clk.mark(s);
				if (warpVec)
					KLAUNCH("6 warpBlendVec", divUp(q1 - q0, WARP_VEC_PIX), WARP_VEC_THREADS, 0, s, warpBlendVecKernel, P, ws.pano.p, q0, q1);
				else
					KLAUNCH("6 warpBlend", divUp(q1 - q0, 256), 256, 0, s, warpBlendKernel, P, ws.pano.p, q0, q1);
				clk.add(STAGE_WARP, a, clk.mark(s), si);
				a = clk.mark(s);
				CHECK(cudaMemcpyAsync(hostPano + 3 * q0, ws.pano.p + 3 * q0, 3 * (size_t)(q1 - q0), cudaMemcpyDeviceToHost, s));
				clk.add(CAT_D2H, a, clk.mark(s), si);
			}
		}
		else
			clk.add(STAGE_WARP, a, clk.mark(s0));
	}
	else
		res.message = "not enough RANSAC inliers";

	// ---- End of the timed region
	if (streams)
	{
		e = clk.mark(s1);
		CHECK(cudaStreamWaitEvent(s0, e, 0));
	}
	cudaEvent_t evEnd = clk.mark(s0);
	CHECK(cudaEventSynchronize(evEnd));
	float total = 0;
	CHECK(cudaEventElapsedTime(&total, evBegin, evEnd));
	res.times.totalMs = total;
	clk.accumulate(res.times);
	for (int s = 0; s < NUM_STAGES; s++)
		res.times.kernelMs += res.times.ms[s];
	res.ok = okH && okW;

	// ---- Not timed: intermediate results for the statistics, --dump and --verify
	int cnt[2][CNT_SIZE];
	CHECK(cudaMemcpy(cnt[0], bA.counters.p, sizeof(cnt[0]), cudaMemcpyDeviceToHost));
	CHECK(cudaMemcpy(cnt[1], bB.counters.p, sizeof(cnt[1]), cudaMemcpyDeviceToHost));
	std::vector<Keypoint> * kps[2] = {&res.kpA, &res.kpB};
	std::vector<Descriptor> * descs[2] = {&res.descA, &res.descB};
	for (int k = 0; k < 2; k++)
	{
		int m = cnt[k][CNT_KP];
		kps[k]->resize(m);
		descs[k]->resize(m);
		if (m > 0)
		{
			CHECK(cudaMemcpy(kps[k]->data(), ws.img[k].kp.p, m * sizeof(Keypoint), cudaMemcpyDeviceToHost));
			CHECK(cudaMemcpy(descs[k]->data(), ws.img[k].desc.p, m * sizeof(Descriptor), cudaMemcpyDeviceToHost));
		}
	}
	res.numKeypointsA = cnt[0][CNT_KP];
	res.numKeypointsB = cnt[1][CNT_KP];
	res.numMatches = n;
	res.matches.resize(n);
	res.inlierMask.assign(n, 0);
	if (n > 0)
		CHECK(cudaMemcpy(res.matches.data(), ws.matches.p, n * sizeof(Match), cudaMemcpyDeviceToHost));
	if (n >= 4)
		CHECK(cudaMemcpy(res.inlierMask.data(), ws.mask.p, n, cudaMemcpyDeviceToHost));
}

void gpuTimelinePrint(FILE * f)
{
	ws.clk.printTimeline(f);
}

void stitchGpu(int version, const ImageRGB & imgA, const ImageRGB & imgB, const Params & params, StitchResult & result)
{
	runPipeline(g_override ? g_overrideCfg : configOf(version), imgA, imgB, params, result);
}

// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Motion-compensated frame interpolation ("frame generation") for chiaki-ng.
//
// Works on top of libplacebo, so it runs on both the Vulkan and the OpenGL
// render backends and on any GPU vendor. For every displayed vsync that falls
// between two decoded stream frames A and B, it:
//
//   1. renders A and B once each into cached RGBA16F textures (same pipeline,
//      scaling and color management as the normal path),
//   2. builds a 3-level luma pyramid (1/2, 1/4, 1/8 resolution),
//   3. estimates a symmetric (bidirectional) motion field centred on the
//      in-between moment t, coarse-to-fine, with a bias towards zero motion
//      so that static HUD elements stay sharp,
//   4. warps A backwards and B forwards along that field and blends them,
//      falling back to a plain cross-fade where the two warps disagree
//      (occlusions, scene cuts, effects the motion model cannot explain).
//
// With a 60 fps PS5 stream on a 120/144 Hz display this produces smooth
// 120/144 fps output. It cannot reduce the game's own input latency; it adds
// roughly half a source frame (~8 ms at 60 fps) because B must be decoded
// before the in-between frame can be shown.

#ifndef CHIAKI_MOTIONINTERP_H
#define CHIAKI_MOTIONINTERP_H

#include <libplacebo/renderer.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/gpu.h>

#include <cstdint>

class MotionInterpolator
{
public:
	enum class Quality { Fast = 0, Balanced = 1, Quality = 2 };

	struct Stats
	{
		uint64_t interpolated = 0;  // vsyncs that received a generated frame
		uint64_t passthrough = 0;   // vsyncs that showed a real frame unchanged
		uint64_t extrapolated = 0;  // vsyncs predicted forward (low latency mode)
		uint64_t fallback = 0;      // calls that returned false (caller renders normally)
	};

	MotionInterpolator(pl_gpu gpu, pl_log log);
	~MotionInterpolator();

	MotionInterpolator(const MotionInterpolator &) = delete;
	MotionInterpolator &operator=(const MotionInterpolator &) = delete;

	void setQuality(Quality q) { quality = q; }
	// When true, the generated frame is tinted so you can see which frames are synthetic.
	void setDebugTint(bool enabled) { debug_tint = enabled; }
	// Low latency mode: always show the newest decoded frame and extrapolate
	// the motion forward from the previous one, instead of waiting for the next
	// frame to interpolate. Adds no waiting, at the cost of more artifacts.
	void setLowLatency(bool enabled) { low_latency = enabled; }

	// Render `mix` into `target`. Returns false when interpolation is not
	// possible (no frame on each side of the vsync, unsupported formats, GPU
	// error...). In that case nothing was drawn and the caller should render
	// normally with pl_render_image_mix().
	bool render(pl_renderer renderer, const struct pl_frame_mix *mix,
	            const struct pl_frame *target, const struct pl_render_params *params);

	// Drop all cached frames (call on stream restart / resolution change).
	void reset();

	const Stats &stats() const { return stat; }

private:
	struct CachedFrame
	{
		uint64_t signature = 0;
		bool valid = false;
		uint64_t last_use = 0;
		pl_tex rgb = nullptr;      // full size, target colorspace
		pl_tex luma[3] = {};       // 1/2, 1/4, 1/8
	};

	bool ensureTex(pl_tex *tex, int w, int h, pl_fmt fmt);
	CachedFrame *prepareFrame(pl_renderer renderer, const struct pl_frame *src, uint64_t sig,
	                          const struct pl_frame *target, const struct pl_render_params *params,
	                          int w, int h);
	bool runPass(pl_tex out, const char *description, const char *header, const char *body,
	             const struct pl_shader_desc *descs, int num_descs,
	             const struct pl_shader_var *vars, int num_vars);
	bool downsample(pl_tex src, pl_tex dst, bool to_luma);
	bool estimate(CachedFrame *a, CachedFrame *b, float t);
	bool warp(CachedFrame *a, CachedFrame *b, float t);
	bool warpExtrapolate(CachedFrame *p, CachedFrame *a, float s);
	bool renderLowLatency(pl_renderer renderer, const struct pl_frame_mix *mix,
	                      const struct pl_frame *target, const struct pl_render_params *params);
	bool ensureSize(int w, int h);
	CachedFrame *findCached(uint64_t sig);
	bool showReal(pl_renderer renderer, const struct pl_frame *f, const struct pl_frame *target,
	              const struct pl_render_params *params);
	bool present(pl_renderer renderer, pl_tex image, const struct pl_frame *target,
	             const struct pl_render_params *params);

	pl_gpu gpu;
	pl_dispatch dp = nullptr;
	pl_fmt fmt_rgba16f = nullptr;

	static constexpr int kCacheSlots = 3;
	CachedFrame cache[kCacheSlots];
	uint64_t use_counter = 0;

	pl_tex flow[3] = {};      // per pyramid level: rg = motion (uv units), b = cost
	pl_tex flow_tmp[3] = {};  // scratch for smoothing
	pl_tex output = nullptr;  // interpolated image

	int width = 0, height = 0;
	Quality quality = Quality::Balanced;
	bool debug_tint = false;
	bool low_latency = false;
	uint64_t newest_sig = 0;   // newest real frame seen (low latency mode)
	uint64_t previous_sig = 0; // the real frame before it
	Stats stat;
};

#endif // CHIAKI_MOTIONINTERP_H

// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Motion-compensated frame interpolation. See motioninterp.h for an overview.

#include "motioninterp.h"

#include <libplacebo/shaders/custom.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace {

// Search parameters per quality level.
struct QualityParams
{
	int coarse_search;   // +- texels searched exhaustively at 1/8 resolution
	int coarse_window;   // matching window radius at 1/8 resolution
	int refine_search;   // +- texels of local search at 1/4 and 1/2 resolution
	int refine_window;   // matching window radius at 1/4 and 1/2 resolution
	bool refine_full;    // also refine at 1/2 resolution
};

QualityParams qualityParams(MotionInterpolator::Quality q)
{
	switch (q) {
	case MotionInterpolator::Quality::Fast:
		return {6, 1, 1, 1, false};
	case MotionInterpolator::Quality::Quality:
		return {10, 2, 2, 2, true};
	case MotionInterpolator::Quality::Balanced:
	default:
		return {8, 2, 1, 1, true};
	}
}

// Shared GLSL. `pos` is the normalised (0..1) position of the output texel.
const char *kLumaWeights = "const vec3 MI_LUMA = vec3(0.2126, 0.7152, 0.0722);\n";

// Matching cost between A sampled backwards and B sampled forwards along v.
// Both A and B are luma pyramids levels; v is in UV units (A->B motion).
std::string costFunction(int window)
{
	char buf[1024];
	std::snprintf(buf, sizeof(buf),
		"float mi_cost(vec2 uv, vec2 v, float t, vec2 px) {\n"
		"    vec2 pa = uv - t * v;\n"
		"    vec2 pb = uv + (1.0 - t) * v;\n"
		"    float c = 0.0;\n"
		"    for (int y = -%d; y <= %d; y++) {\n"
		"        for (int x = -%d; x <= %d; x++) {\n"
		"            vec2 o = vec2(float(x), float(y)) * px;\n"
		"            c += abs(texture(lumA, pa + o).r - texture(lumB, pb + o).r);\n"
		"        }\n"
		"    }\n"
		"    return c * %f;\n"
		"}\n",
		window, window, window, window, 1.0 / double((2 * window + 1) * (2 * window + 1)));
	return buf;
}

} // namespace

MotionInterpolator::MotionInterpolator(pl_gpu gpu, pl_log log)
	: gpu(gpu)
{
	dp = pl_dispatch_create(log, gpu);
	fmt_rgba16f = pl_find_fmt(gpu, PL_FMT_FLOAT, 4, 16, 16,
	                          static_cast<enum pl_fmt_caps>(PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR |
	                                                          PL_FMT_CAP_RENDERABLE));
}

MotionInterpolator::~MotionInterpolator()
{
	for (auto &c : cache) {
		pl_tex_destroy(gpu, &c.rgb);
		for (auto &l : c.luma)
			pl_tex_destroy(gpu, &l);
	}
	for (int i = 0; i < 3; i++) {
		pl_tex_destroy(gpu, &flow[i]);
		pl_tex_destroy(gpu, &flow_tmp[i]);
	}
	pl_tex_destroy(gpu, &output);
	pl_dispatch_destroy(&dp);
}

void MotionInterpolator::reset()
{
	for (auto &c : cache) {
		c.valid = false;
		c.signature = 0;
	}
}

bool MotionInterpolator::ensureTex(pl_tex *tex, int w, int h, pl_fmt fmt)
{
	struct pl_tex_params params = {};
	params.w = w;
	params.h = h;
	params.format = fmt;
	params.sampleable = true;
	params.renderable = true;
	params.storable = (fmt->caps & PL_FMT_CAP_STORABLE) != 0;
	return pl_tex_recreate(gpu, tex, &params);
}

bool MotionInterpolator::runPass(pl_tex out, const char *description, const char *header,
                                 const char *body, const struct pl_shader_desc *descs, int num_descs,
                                 const struct pl_shader_var *vars, int num_vars)
{
	static const float corners[4][2] = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}, {1.f, 1.f}};
	struct pl_shader_va va = {};
	va.attr.name = "pos";
	va.attr.fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2);
	for (int i = 0; i < 4; i++)
		va.data[i] = corners[i];

	struct pl_custom_shader cs = {};
	cs.description = description;
	cs.header = header;
	cs.body = body;
	cs.input = PL_SHADER_SIG_NONE;
	cs.output = PL_SHADER_SIG_COLOR;
	cs.descriptors = descs;
	cs.num_descriptors = num_descs;
	cs.variables = vars;
	cs.num_variables = num_vars;
	cs.vertex_attribs = &va;
	cs.num_vertex_attribs = 1;

	pl_shader sh = pl_dispatch_begin(dp);
	if (!pl_shader_custom(sh, &cs)) {
		pl_dispatch_abort(dp, &sh);
		return false;
	}
	struct pl_dispatch_params dparams = {};
	dparams.shader = &sh;
	dparams.target = out;
	return pl_dispatch_finish(dp, &dparams);
}

static struct pl_shader_desc sampledTex(const char *name, pl_tex tex)
{
	struct pl_shader_desc d = {};
	d.desc.name = name;
	d.desc.type = PL_DESC_SAMPLED_TEX;
	d.binding.object = tex;
	d.binding.address_mode = PL_TEX_ADDRESS_CLAMP;
	d.binding.sample_mode = PL_TEX_SAMPLE_LINEAR;
	return d;
}

bool MotionInterpolator::downsample(pl_tex src, pl_tex dst, bool to_luma)
{
	// The destination is exactly half the size of the source, so one bilinear
	// tap at the destination texel centre averages a 2x2 source block.
	std::string header = kLumaWeights;
	const char *body = to_luma
		? "vec3 c = texture(srcTex, pos).rgb;\n"
		  "color = vec4(dot(c, MI_LUMA), 0.0, 0.0, 1.0);\n"
		: "color = vec4(texture(srcTex, pos).r, 0.0, 0.0, 1.0);\n";
	struct pl_shader_desc d = sampledTex("srcTex", src);
	return runPass(dst, "motioninterp downsample", header.c_str(), body, &d, 1, nullptr, 0);
}

MotionInterpolator::CachedFrame *MotionInterpolator::prepareFrame(
	pl_renderer renderer, const struct pl_frame *src, uint64_t sig,
	const struct pl_frame *target, const struct pl_render_params *params, int w, int h)
{
	use_counter++;
	for (auto &c : cache) {
		if (c.valid && c.signature == sig) {
			c.last_use = use_counter;
			return &c;
		}
	}

	CachedFrame *slot = &cache[0];
	for (auto &c : cache) {
		if (!c.valid) {
			slot = &c;
			break;
		}
		if (c.last_use < slot->last_use)
			slot = &c;
	}
	slot->valid = false;

	if (!ensureTex(&slot->rgb, w, h, fmt_rgba16f))
		return nullptr;
	int lw = w, lh = h;
	for (auto &l : slot->luma) {
		lw = std::max(1, lw / 2);
		lh = std::max(1, lh / 2);
		if (!ensureTex(&l, lw, lh, fmt_rgba16f))
			return nullptr;
	}

	// Render the real frame exactly like the normal path would (same scaler,
	// hooks, tone mapping), but into our texture in the target's colorspace.
	struct pl_frame inter = {};
	inter.num_planes = 1;
	inter.planes[0].texture = slot->rgb;
	inter.planes[0].components = 4;
	for (int i = 0; i < 4; i++)
		inter.planes[0].component_mapping[i] = i;
	inter.repr = pl_color_repr_rgb;
	inter.color = target->color;
	inter.crop = {0.f, 0.f, float(w), float(h)};

	struct pl_render_params p = *params;
	p.frame_mixer = nullptr;
	if (!pl_render_image(renderer, src, &inter, &p))
		return nullptr;

	if (!downsample(slot->rgb, slot->luma[0], true) ||
	    !downsample(slot->luma[0], slot->luma[1], false) ||
	    !downsample(slot->luma[1], slot->luma[2], false))
		return nullptr;

	slot->signature = sig;
	slot->valid = true;
	slot->last_use = use_counter;
	return slot;
}

bool MotionInterpolator::estimate(CachedFrame *a, CachedFrame *b, float t)
{
	const QualityParams qp = qualityParams(quality);

	struct pl_shader_var tvar = {};
	tvar.var = pl_var_float("mi_t");
	tvar.data = &t;
	tvar.dynamic = true;

	// Vector median of the 3x3 neighbourhood: removes isolated wrong vectors
	// while keeping motion boundaries sharp.
	const char *median_body =
		"vec2 px = 1.0 / vec2(textureSize(flowIn, 0));\n"
		"vec4 n[9];\n"
		"for (int i = 0; i < 9; i++)\n"
		"    n[i] = texture(flowIn, pos + vec2(float(i % 3 - 1), float(i / 3 - 1)) * px);\n"
		"int best = 4; float bestd = 1e30;\n"
		"for (int i = 0; i < 9; i++) {\n"
		"    float d = 0.0;\n"
		"    for (int j = 0; j < 9; j++)\n"
		"        d += length((n[i].xy - n[j].xy) / px);\n"
		"    if (d < bestd) { bestd = d; best = i; }\n"
		"}\n"
		"color = n[best];\n";

	auto median = [&](pl_tex in, pl_tex out) {
		struct pl_shader_desc d = sampledTex("flowIn", in);
		d.binding.sample_mode = PL_TEX_SAMPLE_NEAREST;
		return runPass(out, "motioninterp median", nullptr, median_body, &d, 1, nullptr, 0);
	};

	// ---- Coarsest level (1/8): exhaustive search, biased towards zero motion.
	{
		std::string header = costFunction(qp.coarse_window);
		char body[1600];
		std::snprintf(body, sizeof(body),
			"vec2 px = 1.0 / vec2(textureSize(lumA, 0));\n"
			"vec2 best = vec2(0.0);\n"
			"float bestc = mi_cost(pos, vec2(0.0), mi_t, px) - 0.004;\n"
			"for (int y = -%d; y <= %d; y++) {\n"
			"    for (int x = -%d; x <= %d; x++) {\n"
			"        if (x == 0 && y == 0) continue;\n"
			"        vec2 d = vec2(float(x), float(y));\n"
			"        float c = mi_cost(pos, d * px, mi_t, px) + 0.0006 * length(d);\n"
			"        if (c < bestc) { bestc = c; best = d * px; }\n"
			"    }\n"
			"}\n"
			"color = vec4(best, max(bestc, 0.0), 1.0);\n",
			qp.coarse_search, qp.coarse_search, qp.coarse_search, qp.coarse_search);

		struct pl_shader_desc d[2] = {sampledTex("lumA", a->luma[2]), sampledTex("lumB", b->luma[2])};
		if (!runPass(flow_tmp[2], "motioninterp coarse search", header.c_str(), body, d, 2, &tvar, 1))
			return false;
		if (!median(flow_tmp[2], flow[2]))
			return false;
	}

	// ---- Finer levels: candidate propagation + small local search.
	std::string refine_header = costFunction(qp.refine_window);
	char refine_body[2400];
	std::snprintf(refine_body, sizeof(refine_body),
		"vec2 px = 1.0 / vec2(textureSize(lumA, 0));\n"
		"vec2 cpx = 1.0 / vec2(textureSize(flowPrev, 0));\n"
		"vec2 cand[6];\n"
		"cand[0] = texture(flowPrev, pos).xy;\n"
		"cand[1] = texture(flowPrev, pos + vec2(cpx.x, 0.0)).xy;\n"
		"cand[2] = texture(flowPrev, pos - vec2(cpx.x, 0.0)).xy;\n"
		"cand[3] = texture(flowPrev, pos + vec2(0.0, cpx.y)).xy;\n"
		"cand[4] = texture(flowPrev, pos - vec2(0.0, cpx.y)).xy;\n"
		"cand[5] = vec2(0.0);\n"
		"vec2 best = cand[0];\n"
		"float bestc = 1e30;\n"
		"for (int i = 0; i < 6; i++) {\n"
		"    float c = mi_cost(pos, cand[i], mi_t, px)\n"
		"            + 0.0008 * length((cand[i] - cand[0]) / px)\n"
		"            - (i == 5 ? 0.003 : 0.0);\n"
		"    if (c < bestc) { bestc = c; best = cand[i]; }\n"
		"}\n"
		"vec2 centre = best;\n"
		"for (int y = -%d; y <= %d; y++) {\n"
		"    for (int x = -%d; x <= %d; x++) {\n"
		"        if (x == 0 && y == 0) continue;\n"
		"        vec2 v = centre + vec2(float(x), float(y)) * px * 0.5;\n"
		"        float c = mi_cost(pos, v, mi_t, px) + 0.0008 * length((v - cand[0]) / px);\n"
		"        if (c < bestc) { bestc = c; best = v; }\n"
		"    }\n"
		"}\n"
		"color = vec4(best, bestc, 1.0);\n",
		qp.refine_search, qp.refine_search, qp.refine_search, qp.refine_search);

	const int finest = qp.refine_full ? 0 : 1;
	for (int level = 1; level >= finest; level--) {
		struct pl_shader_desc d[3] = {
			sampledTex("lumA", a->luma[level]),
			sampledTex("lumB", b->luma[level]),
			sampledTex("flowPrev", flow[level + 1]),
		};
		if (!runPass(flow_tmp[level], "motioninterp refine", refine_header.c_str(), refine_body,
		             d, 3, &tvar, 1))
			return false;
		if (!median(flow_tmp[level], flow[level]))
			return false;
	}
	return true;
}

bool MotionInterpolator::warp(CachedFrame *a, CachedFrame *b, float t)
{
	const int finest = qualityParams(quality).refine_full ? 0 : 1;
	float tint = debug_tint ? 1.f : 0.f;

	struct pl_shader_var vars[2] = {};
	vars[0].var = pl_var_float("mi_t");
	vars[0].data = &t;
	vars[0].dynamic = true;
	vars[1].var = pl_var_float("mi_tint");
	vars[1].data = &tint;

	// The motion field is low resolution, so near the edge of a moving object
	// the interpolated vector is a mix of object and background motion. Pick,
	// per output pixel, the neighbouring vector whose two warps agree best
	// (small 3x3 window at full resolution). That keeps edges crisp.
	const int ring = quality == Quality::Fast ? 1 : 2;
	char header[1800];
	std::snprintf(header, sizeof(header),
		"%s"
		"float mi_pix_cost(vec2 uv, vec2 v, vec2 px) {\n"
		"    float c = 0.0;\n"
		"    for (int y = -1; y <= 1; y++)\n"
		"        for (int x = -1; x <= 1; x++) {\n"
		"            vec2 o = vec2(float(x), float(y)) * px;\n"
		"            vec3 a = texture(rgbA, uv - mi_t * v + o).rgb;\n"
		"            vec3 b = texture(rgbB, uv + (1.0 - mi_t) * v + o).rgb;\n"
		"            vec3 d = abs(a - b);\n"
		"            c += dot(d, vec3(0.5, 1.0, 0.5));\n"
		"        }\n"
		"    return c / 18.0;\n"
		"}\n"
		"#define MI_RING %d\n",
		kLumaWeights, ring);

	const char *body =
		"vec2 px = 1.0 / vec2(textureSize(rgbA, 0));\n"
		"vec2 fpx = 1.0 / vec2(textureSize(flowTex, 0));\n"
		"vec2 v = texture(flowTex, pos).xy;\n"
		"float bestc = mi_pix_cost(pos, v, px);\n"
		"for (int y = -1; y <= 1; y++)\n"
		"    for (int x = -1; x <= 1; x++) {\n"
		"        if (x == 0 && y == 0) continue;\n"
		"        vec2 cv = texture(flowTex, pos + vec2(float(x), float(y)) * fpx * float(MI_RING)).xy;\n"
		"        float c = mi_pix_cost(pos, cv, px);\n"
		"        if (c < bestc - 0.002) { bestc = c; v = cv; }\n"
		"    }\n"
		"vec4 ca = texture(rgbA, pos - mi_t * v);\n"
		"vec4 cb = texture(rgbB, pos + (1.0 - mi_t) * v);\n"
		"vec4 warped = mix(ca, cb, mi_t);\n"
		// Where both warps agree the motion model is right. Where they
		// disagree (occlusion, scene cut, particles...) show the real frame
		// that is closest in time instead of a ghosted blend.
		"vec4 nearest = mi_t < 0.5 ? texture(rgbA, pos) : texture(rgbB, pos);\n"
		"float w = smoothstep(0.06, 0.20, bestc);\n"
		"color = mix(warped, nearest, w);\n"
		"color.rgb = mix(color.rgb, vec3(1.0, 0.0, 1.0), 0.12 * mi_tint);\n"
		"color.a = 1.0;\n";

	struct pl_shader_desc d[3] = {
		sampledTex("rgbA", a->rgb),
		sampledTex("rgbB", b->rgb),
		sampledTex("flowTex", flow[finest]),
	};
	return runPass(output, "motioninterp warp", header, body, d, 3, vars, 2);
}

bool MotionInterpolator::present(pl_renderer renderer, pl_tex image, const struct pl_frame *target,
                                 const struct pl_render_params *params)
{
	struct pl_frame src = {};
	src.num_planes = 1;
	src.planes[0].texture = image;
	src.planes[0].components = 4;
	for (int i = 0; i < 4; i++)
		src.planes[0].component_mapping[i] = i;
	src.repr = pl_color_repr_rgb;
	src.color = target->color;
	src.crop = {0.f, 0.f, float(image->params.w), float(image->params.h)};

	// The image is already scaled and colour-managed: a plain copy is enough.
	struct pl_render_params p = pl_render_fast_params;
	p.info_callback = params->info_callback;
	p.info_priv = params->info_priv;
	return pl_render_image(renderer, &src, target, &p);
}

MotionInterpolator::CachedFrame *MotionInterpolator::findCached(uint64_t sig)
{
	if (!sig)
		return nullptr;
	for (auto &c : cache) {
		if (c.valid && c.signature == sig)
			return &c;
	}
	return nullptr;
}

bool MotionInterpolator::showReal(pl_renderer renderer, const struct pl_frame *f,
                                  const struct pl_frame *target, const struct pl_render_params *params)
{
	struct pl_render_params p = *params;
	p.frame_mixer = nullptr;
	if (!pl_render_image(renderer, f, target, &p)) {
		stat.fallback++;
		return false;
	}
	stat.passthrough++;
	return true;
}

bool MotionInterpolator::ensureSize(int w, int h)
{
	if (w == width && h == height)
		return true;
	reset();
	newest_sig = previous_sig = 0;
	width = w;
	height = h;
	int lw = w, lh = h;
	bool ok = ensureTex(&output, w, h, fmt_rgba16f);
	for (int l = 0; l < 3 && ok; l++) {
		lw = std::max(1, lw / 2);
		lh = std::max(1, lh / 2);
		ok = ensureTex(&flow[l], lw, lh, fmt_rgba16f) && ensureTex(&flow_tmp[l], lw, lh, fmt_rgba16f);
	}
	if (!ok)
		width = height = 0;
	return ok;
}

bool MotionInterpolator::warpExtrapolate(CachedFrame *p, CachedFrame *a, float s)
{
	// The motion field was estimated with t = 1, so it lives on A's grid and
	// describes the motion from P (one frame ago) to A (now). Predict the
	// image `s` frames after A by pushing A further along that motion.
	const int finest = qualityParams(quality).refine_full ? 0 : 1;
	float one = 1.f;
	float tint = debug_tint ? 1.f : 0.f;

	struct pl_shader_var vars[3] = {};
	vars[0].var = pl_var_float("mi_t");
	vars[0].data = &one;
	vars[1].var = pl_var_float("mi_s");
	vars[1].data = &s;
	vars[1].dynamic = true;
	vars[2].var = pl_var_float("mi_tint");
	vars[2].data = &tint;

	char header[1200];
	std::snprintf(header, sizeof(header),
		"%s"
		"float mi_pix_cost(vec2 uv, vec2 v, vec2 px) {\n"
		"    float c = 0.0;\n"
		"    for (int y = -1; y <= 1; y++)\n"
		"        for (int x = -1; x <= 1; x++) {\n"
		"            vec2 o = vec2(float(x), float(y)) * px;\n"
		"            vec3 a = texture(rgbA, uv - mi_t * v + o).rgb;\n"
		"            vec3 b = texture(rgbB, uv + (1.0 - mi_t) * v + o).rgb;\n"
		"            c += dot(abs(a - b), vec3(0.5, 1.0, 0.5));\n"
		"        }\n"
		"    return c / 18.0;\n"
		"}\n",
		kLumaWeights);

	const char *body =
		"vec2 px = 1.0 / vec2(textureSize(rgbB, 0));\n"
		"vec2 fpx = 1.0 / vec2(textureSize(flowTex, 0));\n"
		"vec2 v = texture(flowTex, pos).xy;\n"
		"float bestc = mi_pix_cost(pos, v, px);\n"
		"for (int y = -1; y <= 1; y++)\n"
		"    for (int x = -1; x <= 1; x++) {\n"
		"        if (x == 0 && y == 0) continue;\n"
		"        vec2 cv = texture(flowTex, pos + vec2(float(x), float(y)) * fpx * 2.0).xy;\n"
		"        float c = mi_pix_cost(pos, cv, px);\n"
		"        if (c < bestc - 0.002) { bestc = c; v = cv; }\n"
		"    }\n"
		"vec4 current = texture(rgbB, pos);\n"
		"vec4 predicted = texture(rgbB, pos - mi_s * v);\n"
		// Where the motion is not trustworthy keep the newest real pixel.
		"float w = smoothstep(0.06, 0.20, bestc);\n"
		"color = mix(predicted, current, w);\n"
		"color.rgb = mix(color.rgb, vec3(0.0, 1.0, 1.0), 0.12 * mi_tint);\n"
		"color.a = 1.0;\n";

	struct pl_shader_desc d[3] = {
		sampledTex("rgbA", p->rgb),
		sampledTex("rgbB", a->rgb),
		sampledTex("flowTex", flow[finest]),
	};
	return runPass(output, "motioninterp extrapolate", header, body, d, 3, vars, 3);
}

bool MotionInterpolator::renderLowLatency(pl_renderer renderer, const struct pl_frame_mix *mix,
                                          const struct pl_frame *target, const struct pl_render_params *params)
{
	// Newest decoded frame, even if its timestamp is still in the future:
	// showing it now is what removes the waiting.
	const int in = mix->num_frames - 1;
	const uint64_t sn = mix->signatures[in];
	if (sn != newest_sig) {
		previous_sig = newest_sig;
		newest_sig = sn;
	}
	const float s = float(std::clamp(-double(mix->timestamps[in]), 0.0, 0.75));
	if (s < 0.05f)
		return showReal(renderer, mix->frames[in], target, params);

	const int w = int(std::lround(std::fabs(target->crop.x1 - target->crop.x0)));
	const int h = int(std::lround(std::fabs(target->crop.y1 - target->crop.y0)));
	if (w < 64 || h < 64 || !ensureSize(w, h))
		return showReal(renderer, mix->frames[in], target, params);

	CachedFrame *fa = prepareFrame(renderer, mix->frames[in], sn, target, params, w, h);
	CachedFrame *fp = nullptr;
	if (fa && in >= 1 && mix->signatures[in - 1] != sn)
		fp = prepareFrame(renderer, mix->frames[in - 1], mix->signatures[in - 1], target, params, w, h);
	else if (fa)
		fp = findCached(previous_sig);
	if (!fa || !fp || !fa->valid || fa->signature != sn || fp == fa)
		return showReal(renderer, mix->frames[in], target, params);

	if (!estimate(fp, fa, 1.0f) || !warpExtrapolate(fp, fa, s) || !present(renderer, output, target, params)) {
		reset();
		return showReal(renderer, mix->frames[in], target, params);
	}
	stat.extrapolated++;
	return true;
}

bool MotionInterpolator::render(pl_renderer renderer, const struct pl_frame_mix *mix,
                                const struct pl_frame *target, const struct pl_render_params *params)
{
	if (!dp || !fmt_rgba16f || !mix || !target || !mix->signatures) {
		stat.fallback++;
		return false;
	}
	if (mix->num_frames < 1) {
		stat.fallback++;
		return false;
	}
	if (low_latency)
		return renderLowLatency(renderer, mix, target, params);

	// Find the real frames on either side of this vsync.
	int ia = -1;
	for (int i = 0; i < mix->num_frames; i++) {
		if (mix->timestamps[i] <= 0)
			ia = i;
	}
	const int ib = ia + 1;
	if (ia < 0 || ib >= mix->num_frames) {
		stat.fallback++;
		return false;
	}

	const double ta = mix->timestamps[ia];
	const double tb = mix->timestamps[ib];
	const double span = tb - ta;
	if (span <= 0.0 || span > 2.5) { // big gap = lost frames, don't invent motion across it
		stat.fallback++;
		return false;
	}
	const float t = float(-ta / span);

	// Vsync lands (almost) exactly on a real frame: just show it.
	if (t < 0.03f || t > 0.97f) {
		const struct pl_frame *f = mix->frames[t < 0.5f ? ia : ib];
		struct pl_render_params p = *params;
		p.frame_mixer = nullptr;
		if (!pl_render_image(renderer, f, target, &p)) {
			stat.fallback++;
			return false;
		}
		stat.passthrough++;
		return true;
	}

	const int w = int(std::lround(std::fabs(target->crop.x1 - target->crop.x0)));
	const int h = int(std::lround(std::fabs(target->crop.y1 - target->crop.y0)));
	if (w < 64 || h < 64) {
		stat.fallback++;
		return false;
	}
	if (!ensureSize(w, h)) {
		stat.fallback++;
		return false;
	}

	// Render target with the video area moved to the origin, for the cache.
	CachedFrame *fa = prepareFrame(renderer, mix->frames[ia], mix->signatures[ia], target, params, w, h);
	CachedFrame *fb = fa ? prepareFrame(renderer, mix->frames[ib], mix->signatures[ib], target, params, w, h) : nullptr;
	// prepareFrame may evict; make sure A is still the one we asked for.
	if (!fa || !fb || fa->signature != mix->signatures[ia] || !fa->valid) {
		stat.fallback++;
		return false;
	}

	if (!estimate(fa, fb, t) || !warp(fa, fb, t) || !present(renderer, output, target, params)) {
		reset();
		stat.fallback++;
		return false;
	}
	stat.interpolated++;
	return true;
}

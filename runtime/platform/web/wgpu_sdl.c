/* SDL_GPU over WebGPU, for the web build (wgpu_sdl.h renames the runtime's SDL_GPU calls to these). Only what the runtime's
 * GPU backend uses: render passes with storage-buffer vertex input (no vertex buffers), samplers, uniforms, copies, blits,
 * mipmaps and fences; no swapchain (frames are read back and drawn on the page's canvas, window.c web_present).
 *
 * Threads: a WebGPU device lives on the JavaScript side of the one thread that made it, and the runtime calls SDL_GPU from
 * several (the render thread, shader build workers, the present thread). Every call that touches WebGPU therefore runs on
 * one thread of ours, the GPU thread, which sits in its event loop (WebGPU's callbacks arrive there) and takes the calls
 * proxied to it in order (emscripten_proxy_sync). A fence is a flag in shared memory: the GPU thread sets it when the queue
 * has finished the work and any read-backs are copied out, and the waiting thread sleeps on it (futex).
 *
 * Shaders arrive as SPIR-V and are translated to WGSL with Tint (spv2wgsl.cc); their resources keep SDL_GPU's layout:
 * group 0 the vertex stage's textures and storage buffers, 1 its uniforms, 2 and 3 the fragment stage's. Each WGSL is read
 * back for the exact binding types (texture kind, sampler kind), from which the pipeline's layout is made. Uniforms go to a
 * ring buffer with dynamic offsets, written through the queue as they're pushed.
 * shortcut: every call is a synchronous proxy (simple and ordered); recording calls can go asynchronous when it shows up as cost. */
#ifdef __EMSCRIPTEN__
#include <SDL3/SDL.h>
#include <emscripten.h>
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <webgpu/webgpu.h>

char *web_spirv_to_wgsl(const uint32_t *words, size_t nwords, char **err);   /* spv2wgsl.cc */

#define SV(s) ((WGPUStringView){ (s), WGPU_STRLEN })
#define MAX_SLOTS 16          /* samplers or storage buffers a stage binds */
#define SAMPLER_OFFSET 32     /* a combined sampler's sampler binding, after the textures (spv2wgsl.cc) */
#define UBO_SLOTS 4
#define UBO_BIND 4096         /* each uniform slot's binding size: the largest block the runtime pushes fits */
#define RING_SIZE (32u << 20) /* the uniform ring: one command buffer's pushes never go round it */

/* ---- the objects */
struct SDL_GPUDevice { int dummy; };
static _Atomic uint32_t next_uid = 1;   /* (a unique id per texture, buffer and sampler: the bind group cache's keys) */
struct SDL_GPUTexture {
	uint32_t uid; WGPUTexture tex; WGPUTextureView view;   /* view: the whole texture, for sampling */
	WGPUTextureFormat wfmt; SDL_GPUTextureFormat sfmt; SDL_GPUTextureType type;
	uint32_t w, h, layers, levels, usage;
	struct { uint32_t level, layer; WGPUTextureView v; } rv[8]; int nrv;   /* render views (a level and layer each) */
};
struct SDL_GPUBuffer { WGPUBuffer buf; uint32_t size, uid; };
struct SDL_GPUTransferBuffer { uint8_t *mem; uint32_t size; };
struct SDL_GPUSampler { WGPUSampler s; uint32_t uid; };
typedef enum { B_NONE, B_TEX, B_SAMPLER, B_STORAGE, B_UNIFORM } BindKind;
typedef struct { BindKind kind; WGPUTextureViewDimension dim; WGPUTextureSampleType st; WGPUSamplerBindingType sbt; } BindInfo;
struct SDL_GPUShader {
	WGPUShaderModule mod; SDL_GPUShaderStage stage; uint32_t nsmp, nsbuf, nubuf;
	BindInfo res[SAMPLER_OFFSET * 2];   /* its group's bindings, as the WGSL declares them */
};
struct SDL_GPUGraphicsPipeline {
	WGPURenderPipeline p; WGPUBindGroupLayout bgl[4]; WGPUBindGroup ubg[2];   /* ubg: groups 1 and 3, the uniform ring */
	BindInfo res[2][SAMPLER_OFFSET * 2]; uint32_t nubuf[2];
};
struct SDL_GPUFence { _Atomic int done; _Atomic int pending; _Atomic int owners; uint64_t t_submit; };   /* owners: the caller and the GPU side; the last to let go frees it */
typedef struct { WGPUBuffer buf; uint8_t *dst; uint32_t rows, row_bytes, pitch, depth, dst_pitch, dst_rows_per_layer; } Readback;
struct SDL_GPUCommandBuffer {
	WGPUCommandEncoder enc; WGPURenderPassEncoder rp;
	SDL_GPUGraphicsPipeline *pipe;
	SDL_GPUTextureSamplerBinding smp[2][MAX_SLOTS]; SDL_GPUBuffer *sbuf[2][MAX_SLOTS];
	uint8_t ubo[2][UBO_SLOTS][UBO_BIND]; uint32_t ubo_len[2][UBO_SLOTS], ubo_off[2][UBO_SLOTS]; int ubo_dirty[2], res_dirty[2];
	Readback *rb; int nrb, cap_rb;
	WGPUBuffer *drop; int ndrop, cap_drop;   /* staging buffers to release once submitted */
	struct Cmd_ *cmd; int ncmd, cap_cmd;     /* the recording (Cmd) */
	uint32_t rt_w, rt_h;
};

static struct {
	pthread_t thr; int up; WGPUInstance inst; WGPUAdapter adapter; WGPUDevice dev; WGPUQueue queue;
	WGPUBuffer ring; uint32_t ring_at; uint8_t *ring_cpu;   /* ring_cpu: this replay's uniforms, written to the ring in one go at its submit */
	WGPUFeatureName feats[16]; int nfeats;
	WGPUSampler blit_smp[2]; WGPUShaderModule blit_mod;
	struct { WGPUTextureFormat f; WGPURenderPipeline p; } blit_p[16]; int nblit;
} g;

/* RECOMP_WGPU_STATS=1: a line every 2 s of where the time went (replay on the GPU thread, waits for fences, uploads) */
static struct { _Atomic uint64_t replay_us, wait_us, proxy_us, proxies, fence_lat_us, fence_lat_max, fences, up_bytes, cmds, submits, uploads, readbacks, rb_bytes, binds; uint64_t t0; int on; } st;
static void stats_tick(void) {
	if (!st.on) return;
	const uint64_t now = (uint64_t)(emscripten_get_now() * 1000.0);
	if (!st.t0) { st.t0 = now; return; }
	if (now - st.t0 < 2000000) return;
	if (st.fences) fprintf(stderr, "wgpu fences /2s: %llu, submit to done avg %.1f ms, max %.1f ms\n", (unsigned long long)st.fences, st.fence_lat_us / 1000.0 / st.fences, st.fence_lat_max / 1000.0);
	st.fences = st.fence_lat_us = st.fence_lat_max = 0;
	fprintf(stderr, "wgpu stats /2s: %llu calls to the GPU thread %.0f ms, %llu submits, %llu cmds, replay %.0f ms, fence waits %.0f ms, %llu uploads (%.1f MB), %llu read-backs (%.1f MB), %llu bind groups\n",
		(unsigned long long)st.proxies, st.proxy_us / 1000.0, (unsigned long long)st.submits, (unsigned long long)st.cmds, st.replay_us / 1000.0, st.wait_us / 1000.0, (unsigned long long)st.uploads, st.up_bytes / 1048576.0,
		(unsigned long long)st.readbacks, st.rb_bytes / 1048576.0, (unsigned long long)st.binds);
	st.t0 = now; st.proxies = st.proxy_us = st.replay_us = st.wait_us = st.up_bytes = st.cmds = st.submits = st.uploads = st.readbacks = st.rb_bytes = st.binds = 0;
}
static uint64_t now_us(void) { return (uint64_t)(emscripten_get_now() * 1000.0); }
static uint64_t st_binds;
/* made bind groups, kept (direct-mapped by a hash of what they bind; a slot's old group is let go when another lands there) */
#define BG_CACHE 8192
static struct { WGPUBindGroupLayout l; uint32_t n, key[SAMPLER_OFFSET * 2 * 2]; WGPUBindGroup bg; } bgc[BG_CACHE];   /* (GPU thread: bind groups made this replay) */

/* ---- the GPU thread */
/* (an asynchronous proxy and our own wait: emscripten_proxy_sync reported some calls as cancelled from this thread, which
 * returns to its event loop between them) */
typedef struct { void (*fn)(void *); void *arg; _Atomic int done; } Call;
static void run_call(void *a) { Call *c = a; c->fn(c->arg); atomic_store(&c->done, 1); emscripten_futex_wake((void *)&c->done, 1); }
static void on_gpu(void (*fn)(void *), void *arg) {
	if (pthread_equal(pthread_self(), g.thr)) { fn(arg); return; }
	Call c = { fn, arg, 0 }; const uint64_t t0 = now_us();
	if (!emscripten_proxy_async(emscripten_proxy_get_system_queue(), g.thr, run_call, &c)) { fprintf(stderr, "wgpu: a call to the GPU thread was refused\n"); return; }
	while (!atomic_load(&c.done)) emscripten_futex_wait((void *)&c.done, 0, 100.0);
	st.proxies++; st.proxy_us += now_us() - t0;
}
static void *gpu_main(void *x) { (void)x; emscripten_runtime_keepalive_push(); emscripten_unwind_to_js_event_loop(); return 0; }   /* (kept alive: it lives in its event loop, taking calls) */

static void on_error(const WGPUDevice *d, WGPUErrorType t, WGPUStringView m, void *a, void *b) {
	(void)d; (void)a; (void)b;
	static int n; if (n++ < 200) fprintf(stderr, "wgpu error %d: %.*s\n", (int)t, (int)(m.length == WGPU_STRLEN ? strlen(m.data) : m.length), m.data);
}
static void on_lost(const WGPUDevice *d, WGPUDeviceLostReason r, WGPUStringView m, void *a, void *b) {
	(void)d; (void)a; (void)b; fprintf(stderr, "wgpu: device lost (%d): %.*s\n", (int)r, (int)(m.length == WGPU_STRLEN ? strlen(m.data) : m.length), m.data);
}
static void on_device(WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView m, void *ctx, void *b) {
	(void)b;
	if (s != WGPURequestDeviceStatus_Success) fprintf(stderr, "wgpu: no device: %.*s\n", (int)(m.length == WGPU_STRLEN ? strlen(m.data) : m.length), m.data);
	else { g.dev = d; g.queue = wgpuDeviceGetQueue(d); }
	emscripten_proxy_finish(ctx);
}
static void on_adapter(WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView m, void *ctx, void *b) {
	(void)b;
	if (s != WGPURequestAdapterStatus_Success) { fprintf(stderr, "wgpu: no adapter: %.*s\n", (int)(m.length == WGPU_STRLEN ? strlen(m.data) : m.length), m.data); emscripten_proxy_finish(ctx); return; }
	g.adapter = a;
	/* the features the runtime's formats and states need, where the adapter has them */
	static const WGPUFeatureName want[] = { WGPUFeatureName_Float32Filterable, WGPUFeatureName_TextureCompressionBC, WGPUFeatureName_RG11B10UfloatRenderable,
		WGPUFeatureName_Depth32FloatStencil8, WGPUFeatureName_DepthClipControl, WGPUFeatureName_BGRA8UnormStorage };
	for (unsigned i = 0; i < sizeof want / sizeof *want; i++) if (wgpuAdapterHasFeature(a, want[i])) g.feats[g.nfeats++] = want[i];
	WGPULimits lim = WGPU_LIMITS_INIT; wgpuAdapterGetLimits(a, &lim);
	WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
	dd.requiredFeatureCount = (size_t)g.nfeats; dd.requiredFeatures = g.feats; dd.requiredLimits = &lim;   /* (all the adapter allows: storage buffer sizes) */
	dd.uncapturedErrorCallbackInfo.callback = on_error;
	dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous; dd.deviceLostCallbackInfo.callback = on_lost;
	wgpuAdapterRequestDevice(a, &dd, (WGPURequestDeviceCallbackInfo){ .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_device, .userdata1 = ctx });
}
static void start_device(em_proxying_ctx *ctx, void *x) {
	(void)x;
	g.inst = wgpuCreateInstance(0);
	WGPURequestAdapterOptions o = WGPU_REQUEST_ADAPTER_OPTIONS_INIT; o.powerPreference = WGPUPowerPreference_HighPerformance;
	wgpuInstanceRequestAdapter(g.inst, &o, (WGPURequestAdapterCallbackInfo){ .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_adapter, .userdata1 = ctx });
}
static void make_ring(void *x) {
	(void)x;
	WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = RING_SIZE; bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
	g.ring = wgpuDeviceCreateBuffer(g.dev, &bd); g.ring_cpu = calloc(1, RING_SIZE);
}

static SDL_GPUDevice the_device;
SDL_GPUDevice *WSDL_CreateGPUDeviceWithProperties(SDL_PropertiesID p) {
	(void)p;
	if (g.up) return g.dev ? &the_device : 0;
	g.up = 1;
	pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 1u << 20);
	if (pthread_create(&g.thr, &at, gpu_main, 0)) return 0;
	fprintf(stderr, "wgpu: GPU thread started, asking for a device\n");
	emscripten_proxy_sync_with_ctx(emscripten_proxy_get_system_queue(), g.thr, start_device, 0);
	fprintf(stderr, "wgpu: device answer: %p\n", (void *)g.dev);
	if (!g.dev) { fprintf(stderr, "wgpu: no WebGPU device: rendering on the software path\n"); return 0; }
	on_gpu(make_ring, 0);
	st.on = getenv("RECOMP_WGPU_STATS") != 0;
	fprintf(stderr, "wgpu: WebGPU device (%d optional features)\n", g.nfeats);
	return &the_device;
}
SDL_GPUDevice *WSDL_CreateGPUDevice(SDL_GPUShaderFormat f, bool debug, const char *name) { (void)f; (void)debug; (void)name; return WSDL_CreateGPUDeviceWithProperties(0); }
const char *WSDL_GetGPUDeviceDriver(SDL_GPUDevice *d) { (void)d; return "webgpu"; }
SDL_GPUShaderFormat WSDL_GetGPUShaderFormats(SDL_GPUDevice *d) { (void)d; return SDL_GPU_SHADERFORMAT_SPIRV; }
SDL_PropertiesID WSDL_GetGPUDeviceProperties(SDL_GPUDevice *d) {
	(void)d; static SDL_PropertiesID p; if (!p) { p = SDL_CreateProperties(); SDL_SetStringProperty(p, SDL_PROP_GPU_DEVICE_NAME_STRING, "WebGPU"); SDL_SetStringProperty(p, SDL_PROP_GPU_DEVICE_DRIVER_NAME_STRING, "webgpu"); }
	return p;
}
bool WSDL_ClaimWindowForGPUDevice(SDL_GPUDevice *d, SDL_Window *w) { (void)d; (void)w; return false; }
bool WSDL_WindowSupportsGPUPresentMode(SDL_GPUDevice *d, SDL_Window *w, SDL_GPUPresentMode m) { (void)d; (void)w; (void)m; return false; }
bool WSDL_SetGPUSwapchainParameters(SDL_GPUDevice *d, SDL_Window *w, SDL_GPUSwapchainComposition c, SDL_GPUPresentMode m) { (void)d; (void)w; (void)c; (void)m; return false; }
SDL_GPUTextureFormat WSDL_GetGPUSwapchainTextureFormat(SDL_GPUDevice *d, SDL_Window *w) { (void)d; (void)w; return SDL_GPU_TEXTUREFORMAT_INVALID; }
bool WSDL_WaitAndAcquireGPUSwapchainTexture(SDL_GPUCommandBuffer *c, SDL_Window *w, SDL_GPUTexture **t, Uint32 *ww, Uint32 *hh) { (void)c; (void)w; *t = 0; if (ww) *ww = 0; if (hh) *hh = 0; return false; }
bool WSDL_SetGPUAllowedFramesInFlight(SDL_GPUDevice *d, Uint32 n) { (void)d; (void)n; return true; }

/* ---- formats */
static int has_feat(WGPUFeatureName f) { for (int i = 0; i < g.nfeats; i++) if (g.feats[i] == f) return 1; return 0; }
static WGPUTextureFormat wfmt(SDL_GPUTextureFormat f) {
	switch (f) {
	case SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM: return WGPUTextureFormat_RGBA8Unorm;
	case SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM_SRGB: return WGPUTextureFormat_RGBA8UnormSrgb;
	case SDL_GPU_TEXTUREFORMAT_R8G8B8A8_SNORM: return WGPUTextureFormat_RGBA8Snorm;
	case SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UINT: return WGPUTextureFormat_RGBA8Uint;
	case SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM: return WGPUTextureFormat_BGRA8Unorm;
	case SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM_SRGB: return WGPUTextureFormat_BGRA8UnormSrgb;
	case SDL_GPU_TEXTUREFORMAT_R8_UNORM: return WGPUTextureFormat_R8Unorm;
	case SDL_GPU_TEXTUREFORMAT_R8G8_UNORM: return WGPUTextureFormat_RG8Unorm;
	case SDL_GPU_TEXTUREFORMAT_R8_UINT: return WGPUTextureFormat_R8Uint;
	case SDL_GPU_TEXTUREFORMAT_R16_FLOAT: return WGPUTextureFormat_R16Float;
	case SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT: return WGPUTextureFormat_RG16Float;
	case SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT: return WGPUTextureFormat_RGBA16Float;
	case SDL_GPU_TEXTUREFORMAT_R16_UINT: return WGPUTextureFormat_R16Uint;
	case SDL_GPU_TEXTUREFORMAT_R32_FLOAT: return WGPUTextureFormat_R32Float;
	case SDL_GPU_TEXTUREFORMAT_R32G32_FLOAT: return WGPUTextureFormat_RG32Float;
	case SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT: return WGPUTextureFormat_RGBA32Float;
	case SDL_GPU_TEXTUREFORMAT_R32_UINT: return WGPUTextureFormat_R32Uint;
	case SDL_GPU_TEXTUREFORMAT_R32G32_UINT: return WGPUTextureFormat_RG32Uint;
	case SDL_GPU_TEXTUREFORMAT_R32G32B32A32_UINT: return WGPUTextureFormat_RGBA32Uint;
	case SDL_GPU_TEXTUREFORMAT_R11G11B10_UFLOAT: return WGPUTextureFormat_RG11B10Ufloat;
	case SDL_GPU_TEXTUREFORMAT_R10G10B10A2_UNORM: return WGPUTextureFormat_RGB10A2Unorm;
	case SDL_GPU_TEXTUREFORMAT_D16_UNORM: return WGPUTextureFormat_Depth16Unorm;
	case SDL_GPU_TEXTUREFORMAT_D24_UNORM: return WGPUTextureFormat_Depth24Plus;
	case SDL_GPU_TEXTUREFORMAT_D32_FLOAT: return WGPUTextureFormat_Depth32Float;
	case SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT: return WGPUTextureFormat_Depth24PlusStencil8;
	case SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT: return WGPUTextureFormat_Depth32FloatStencil8;
	case SDL_GPU_TEXTUREFORMAT_BC1_RGBA_UNORM: return WGPUTextureFormat_BC1RGBAUnorm;
	case SDL_GPU_TEXTUREFORMAT_BC2_RGBA_UNORM: return WGPUTextureFormat_BC2RGBAUnorm;
	case SDL_GPU_TEXTUREFORMAT_BC3_RGBA_UNORM: return WGPUTextureFormat_BC3RGBAUnorm;
	case SDL_GPU_TEXTUREFORMAT_BC4_R_UNORM: return WGPUTextureFormat_BC4RUnorm;
	case SDL_GPU_TEXTUREFORMAT_BC5_RG_UNORM: return WGPUTextureFormat_BC5RGUnorm;
	default: return WGPUTextureFormat_Undefined;
	}
}
static int is_depth(WGPUTextureFormat f) { return f == WGPUTextureFormat_Depth16Unorm || f == WGPUTextureFormat_Depth24Plus || f == WGPUTextureFormat_Depth32Float || f == WGPUTextureFormat_Depth24PlusStencil8 || f == WGPUTextureFormat_Depth32FloatStencil8; }
static int has_stencil(WGPUTextureFormat f) { return f == WGPUTextureFormat_Depth24PlusStencil8 || f == WGPUTextureFormat_Depth32FloatStencil8; }
static int is_bc(WGPUTextureFormat f) { return f >= WGPUTextureFormat_BC1RGBAUnorm && f <= WGPUTextureFormat_BC7RGBAUnormSrgb; }
static uint32_t texel_bytes(WGPUTextureFormat f) {   /* a texel's bytes (a 4x4 block's for BC) */
	switch (f) {
	case WGPUTextureFormat_R8Unorm: case WGPUTextureFormat_R8Uint: return 1;
	case WGPUTextureFormat_RG8Unorm: case WGPUTextureFormat_R16Float: case WGPUTextureFormat_R16Uint: case WGPUTextureFormat_Depth16Unorm: return 2;
	case WGPUTextureFormat_RG32Float: case WGPUTextureFormat_RG32Uint: case WGPUTextureFormat_RGBA16Float: return 8;
	case WGPUTextureFormat_RGBA32Float: case WGPUTextureFormat_RGBA32Uint: return 16;
	case WGPUTextureFormat_BC1RGBAUnorm: case WGPUTextureFormat_BC4RUnorm: return 8;
	case WGPUTextureFormat_BC2RGBAUnorm: case WGPUTextureFormat_BC3RGBAUnorm: case WGPUTextureFormat_BC5RGUnorm: return 16;
	case WGPUTextureFormat_Depth32FloatStencil8: return 4;   /* (the depth aspect's) */
	default: return 4;
	}
}
bool WSDL_GPUTextureSupportsFormat(SDL_GPUDevice *d, SDL_GPUTextureFormat f, SDL_GPUTextureType t, SDL_GPUTextureUsageFlags u) {
	(void)d; (void)t;
	WGPUTextureFormat w = wfmt(f);
	if (w == WGPUTextureFormat_Undefined) return false;
	if (is_bc(w)) return has_feat(WGPUFeatureName_TextureCompressionBC) && !(u & (SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET));
	if (w == WGPUTextureFormat_RG11B10Ufloat && (u & SDL_GPU_TEXTUREUSAGE_COLOR_TARGET)) return has_feat(WGPUFeatureName_RG11B10UfloatRenderable);
	if (w == WGPUTextureFormat_Depth32FloatStencil8) return has_feat(WGPUFeatureName_Depth32FloatStencil8);
	if (w == WGPUTextureFormat_RGBA8Snorm && (u & SDL_GPU_TEXTUREUSAGE_COLOR_TARGET)) return false;
	return true;
}

/* ---- textures, buffers, samplers */
typedef struct { const SDL_GPUTextureCreateInfo *ci; SDL_GPUTexture *t; } TexArgs;
static void tex_create(void *a) {
	TexArgs *x = a; const SDL_GPUTextureCreateInfo *ci = x->ci; SDL_GPUTexture *t = x->t;
	WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
	td.format = t->wfmt;
	td.size = (WGPUExtent3D){ ci->width, ci->height, ci->layer_count_or_depth ? ci->layer_count_or_depth : 1 };
	td.dimension = ci->type == SDL_GPU_TEXTURETYPE_3D ? WGPUTextureDimension_3D : WGPUTextureDimension_2D;
	td.mipLevelCount = ci->num_levels ? ci->num_levels : 1;
	td.sampleCount = 1;
	td.usage = WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
	if (ci->usage & (SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET)) td.usage |= WGPUTextureUsage_RenderAttachment;
	if (!is_bc(t->wfmt) && !is_depth(t->wfmt) && t->wfmt != WGPUTextureFormat_RGBA8Snorm && t->wfmt != WGPUTextureFormat_RG11B10Ufloat) td.usage |= WGPUTextureUsage_RenderAttachment;   /* (blits and mipmaps draw into it) */
	t->tex = wgpuDeviceCreateTexture(g.dev, &td);
	WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
	vd.dimension = ci->type == SDL_GPU_TEXTURETYPE_3D ? WGPUTextureViewDimension_3D : ci->type == SDL_GPU_TEXTURETYPE_CUBE ? WGPUTextureViewDimension_Cube
		: ci->type == SDL_GPU_TEXTURETYPE_CUBE_ARRAY ? WGPUTextureViewDimension_CubeArray : ci->type == SDL_GPU_TEXTURETYPE_2D_ARRAY ? WGPUTextureViewDimension_2DArray : WGPUTextureViewDimension_2D;
	if (has_stencil(t->wfmt)) vd.aspect = WGPUTextureAspect_DepthOnly;   /* (sampling reads the depth) */
	t->view = wgpuTextureCreateView(t->tex, &vd);
}
SDL_GPUTexture *WSDL_CreateGPUTexture(SDL_GPUDevice *d, const SDL_GPUTextureCreateInfo *ci) {
	(void)d;
	WGPUTextureFormat f = wfmt(ci->format);
	if (f == WGPUTextureFormat_Undefined) { fprintf(stderr, "wgpu: texture format %d not mapped\n", (int)ci->format); return 0; }
	SDL_GPUTexture *t = calloc(1, sizeof *t); t->uid = atomic_fetch_add(&next_uid, 1);
	t->wfmt = f; t->sfmt = ci->format; t->type = ci->type; t->w = ci->width; t->h = ci->height;
	t->layers = ci->layer_count_or_depth ? ci->layer_count_or_depth : 1; t->levels = ci->num_levels ? ci->num_levels : 1; t->usage = ci->usage;
	TexArgs x = { ci, t }; on_gpu(tex_create, &x);
	if (!t->tex) { free(t); return 0; }
	return t;
}
static void tex_release(void *a) {
	SDL_GPUTexture *t = a;
	for (int i = 0; i < t->nrv; i++) wgpuTextureViewRelease(t->rv[i].v);
	if (t->view) wgpuTextureViewRelease(t->view);
	if (t->tex) { wgpuTextureDestroy(t->tex); wgpuTextureRelease(t->tex); }
}
void WSDL_ReleaseGPUTexture(SDL_GPUDevice *d, SDL_GPUTexture *t) { (void)d; if (!t) return; on_gpu(tex_release, t); free(t); }
static WGPUTextureView render_view(SDL_GPUTexture *t, uint32_t level, uint32_t layer) {   /* (GPU thread) */
	for (int i = 0; i < t->nrv; i++) if (t->rv[i].level == level && t->rv[i].layer == layer) return t->rv[i].v;
	WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
	vd.dimension = WGPUTextureViewDimension_2D; vd.baseMipLevel = level; vd.mipLevelCount = 1; vd.baseArrayLayer = layer; vd.arrayLayerCount = 1;
	WGPUTextureView v = wgpuTextureCreateView(t->tex, &vd);
	if (t->nrv < 8) { t->rv[t->nrv].level = level; t->rv[t->nrv].layer = layer; t->rv[t->nrv++].v = v; }
	return v;
}

typedef struct { const SDL_GPUBufferCreateInfo *ci; SDL_GPUBuffer *b; } BufArgs;
static void buf_create(void *a) {
	BufArgs *x = a;
	WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
	bd.size = (x->ci->size + 3u) & ~3u;
	bd.usage = WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
	if (x->ci->usage & SDL_GPU_BUFFERUSAGE_INDEX) bd.usage |= WGPUBufferUsage_Index;
	if (x->ci->usage & SDL_GPU_BUFFERUSAGE_VERTEX) bd.usage |= WGPUBufferUsage_Vertex;
	if (x->ci->usage & (SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE)) bd.usage |= WGPUBufferUsage_Storage;
	if (x->ci->usage & SDL_GPU_BUFFERUSAGE_INDIRECT) bd.usage |= WGPUBufferUsage_Indirect;
	x->b->buf = wgpuDeviceCreateBuffer(g.dev, &bd);
}
SDL_GPUBuffer *WSDL_CreateGPUBuffer(SDL_GPUDevice *d, const SDL_GPUBufferCreateInfo *ci) {
	(void)d;
	SDL_GPUBuffer *b = calloc(1, sizeof *b); b->size = ci->size; b->uid = atomic_fetch_add(&next_uid, 1);
	BufArgs x = { ci, b }; on_gpu(buf_create, &x);
	if (!b->buf) { free(b); return 0; }
	return b;
}
static void buf_release(void *a) { SDL_GPUBuffer *b = a; wgpuBufferDestroy(b->buf); wgpuBufferRelease(b->buf); }
void WSDL_ReleaseGPUBuffer(SDL_GPUDevice *d, SDL_GPUBuffer *b) { (void)d; if (!b) return; on_gpu(buf_release, b); free(b); }

/* transfer buffers are plain memory: uploads and downloads go through staging buffers of WebGPU's own at the copy */
SDL_GPUTransferBuffer *WSDL_CreateGPUTransferBuffer(SDL_GPUDevice *d, const SDL_GPUTransferBufferCreateInfo *ci) {
	(void)d; SDL_GPUTransferBuffer *t = calloc(1, sizeof *t); t->size = ci->size; t->mem = calloc(1, ci->size ? ci->size : 1); return t;
}
void WSDL_ReleaseGPUTransferBuffer(SDL_GPUDevice *d, SDL_GPUTransferBuffer *t) { (void)d; if (!t) return; free(t->mem); free(t); }
void *WSDL_MapGPUTransferBuffer(SDL_GPUDevice *d, SDL_GPUTransferBuffer *t, bool cycle) { (void)d; (void)cycle; return t->mem; }
void WSDL_UnmapGPUTransferBuffer(SDL_GPUDevice *d, SDL_GPUTransferBuffer *t) { (void)d; (void)t; }

static WGPUAddressMode amode(SDL_GPUSamplerAddressMode m) { return m == SDL_GPU_SAMPLERADDRESSMODE_MIRRORED_REPEAT ? WGPUAddressMode_MirrorRepeat : m == SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE ? WGPUAddressMode_ClampToEdge : WGPUAddressMode_Repeat; }
static WGPUCompareFunction cmpf(SDL_GPUCompareOp c) {
	switch (c) { case SDL_GPU_COMPAREOP_NEVER: return WGPUCompareFunction_Never; case SDL_GPU_COMPAREOP_LESS: return WGPUCompareFunction_Less; case SDL_GPU_COMPAREOP_EQUAL: return WGPUCompareFunction_Equal;
	case SDL_GPU_COMPAREOP_LESS_OR_EQUAL: return WGPUCompareFunction_LessEqual; case SDL_GPU_COMPAREOP_GREATER: return WGPUCompareFunction_Greater; case SDL_GPU_COMPAREOP_NOT_EQUAL: return WGPUCompareFunction_NotEqual;
	case SDL_GPU_COMPAREOP_GREATER_OR_EQUAL: return WGPUCompareFunction_GreaterEqual; default: return WGPUCompareFunction_Always; }
}
typedef struct { const SDL_GPUSamplerCreateInfo *ci; SDL_GPUSampler *s; } SmpArgs;
static void smp_create(void *a) {
	SmpArgs *x = a; const SDL_GPUSamplerCreateInfo *ci = x->ci;
	WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
	sd.addressModeU = amode(ci->address_mode_u); sd.addressModeV = amode(ci->address_mode_v); sd.addressModeW = amode(ci->address_mode_w);
	sd.magFilter = ci->mag_filter == SDL_GPU_FILTER_LINEAR ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
	sd.minFilter = ci->min_filter == SDL_GPU_FILTER_LINEAR ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
	sd.mipmapFilter = ci->mipmap_mode == SDL_GPU_SAMPLERMIPMAPMODE_LINEAR ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
	sd.lodMinClamp = ci->min_lod; sd.lodMaxClamp = ci->max_lod > ci->min_lod ? ci->max_lod : 32.0f;
	if (ci->enable_compare) sd.compare = cmpf(ci->compare_op);
	sd.maxAnisotropy = ci->enable_anisotropy && ci->max_anisotropy >= 1 && sd.magFilter == WGPUFilterMode_Linear && sd.minFilter == WGPUFilterMode_Linear && sd.mipmapFilter == WGPUMipmapFilterMode_Linear ? (uint16_t)ci->max_anisotropy : 1;
	x->s->s = wgpuDeviceCreateSampler(g.dev, &sd);
}
SDL_GPUSampler *WSDL_CreateGPUSampler(SDL_GPUDevice *d, const SDL_GPUSamplerCreateInfo *ci) {
	(void)d; SDL_GPUSampler *s = calloc(1, sizeof *s); s->uid = atomic_fetch_add(&next_uid, 1); SmpArgs x = { ci, s }; on_gpu(smp_create, &x); return s;
}
static void smp_release(void *a) { wgpuSamplerRelease(((SDL_GPUSampler *)a)->s); }
void WSDL_ReleaseGPUSampler(SDL_GPUDevice *d, SDL_GPUSampler *s) { (void)d; if (!s) return; on_gpu(smp_release, s); free(s); }

/* ---- shaders: SPIR-V to WGSL, and the WGSL's bindings read back */
static void parse_bindings(const char *wgsl, int group, BindInfo *res) {
	char pat[32]; snprintf(pat, sizeof pat, "@group(%du) @binding(", group);
	for (const char *p = strstr(wgsl, pat); p; p = strstr(p + 1, pat)) {
		int b = atoi(p + strlen(pat)); if (b < 0 || b >= SAMPLER_OFFSET * 2) continue;
		const char *var = strstr(p, " var"); const char *colon = var ? strchr(var, ':') : 0; const char *eol = strchr(p, ';');
		if (!var || !colon || (eol && colon > eol)) continue;
		const char *ty = colon + 1; while (*ty == ' ') ty++;
		BindInfo *r = &res[b];
		if (!strncmp(var, " var<uniform>", 13)) r->kind = B_UNIFORM;
		else if (!strncmp(var, " var<storage", 12)) r->kind = B_STORAGE;
		else if (!strncmp(ty, "sampler_comparison", 18)) { r->kind = B_SAMPLER; r->sbt = WGPUSamplerBindingType_Comparison; }
		else if (!strncmp(ty, "sampler", 7)) { r->kind = B_SAMPLER; r->sbt = WGPUSamplerBindingType_Filtering; }
		else if (!strncmp(ty, "texture_", 8)) {
			r->kind = B_TEX;
			const int depth = !strncmp(ty, "texture_depth_", 14); const char *k = ty + (depth ? 14 : 8);
			r->dim = !strncmp(k, "2d_array", 8) ? WGPUTextureViewDimension_2DArray : !strncmp(k, "cube_array", 10) ? WGPUTextureViewDimension_CubeArray
				: !strncmp(k, "cube", 4) ? WGPUTextureViewDimension_Cube : !strncmp(k, "3d", 2) ? WGPUTextureViewDimension_3D : WGPUTextureViewDimension_2D;
			const char *lt = strchr(ty, '<');
			r->st = depth ? WGPUTextureSampleType_Depth : lt && !strncmp(lt, "<u32", 4) ? WGPUTextureSampleType_Uint : lt && !strncmp(lt, "<i32", 4) ? WGPUTextureSampleType_Sint : WGPUTextureSampleType_Float;
		}
	}
}
typedef struct { const char *wgsl; SDL_GPUShader *s; } ShArgs;
static void sh_create(void *a) {
	ShArgs *x = a;
	WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT; src.code = SV(x->wgsl);
	WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT; md.nextInChain = &src.chain;
	x->s->mod = wgpuDeviceCreateShaderModule(g.dev, &md);
}
SDL_GPUShader *WSDL_CreateGPUShader(SDL_GPUDevice *d, const SDL_GPUShaderCreateInfo *ci) {
	(void)d;
	if (ci->format != SDL_GPU_SHADERFORMAT_SPIRV) { SDL_SetError("wgpu: SPIR-V shaders only"); return 0; }
	char *err = 0, *wgsl = web_spirv_to_wgsl((const uint32_t *)ci->code, ci->code_size / 4, &err);
	if (!wgsl) { static int n; if (n++ < 20) fprintf(stderr, "wgpu: shader not translated: %.300s\n", err ? err : "?"); SDL_SetError("wgpu: %s", err ? err : "translation failed"); free(err); return 0; }
	SDL_GPUShader *s = calloc(1, sizeof *s);
	s->stage = ci->stage; s->nsmp = ci->num_samplers; s->nsbuf = ci->num_storage_buffers; s->nubuf = ci->num_uniform_buffers;
	const int base = ci->stage == SDL_GPU_SHADERSTAGE_FRAGMENT ? 2 : 0;
	BindInfo ub[SAMPLER_OFFSET * 2] = {0};
	parse_bindings(wgsl, base, s->res); parse_bindings(wgsl, base + 1, ub);
	if (getenv("RECOMP_WGPU_DUMP_WGSL")) { char p[256]; snprintf(p, sizeof p, "%s/%p_%s.wgsl", getenv("RECOMP_WGPU_DUMP_WGSL"), (void *)s, base ? "frag" : "vert"); FILE *f = fopen(p, "w"); if (f) { fputs(wgsl, f); fclose(f); } }
	ShArgs x = { wgsl, s }; on_gpu(sh_create, &x);
	free(wgsl);
	return s;
}
static void sh_release(void *a) { wgpuShaderModuleRelease(((SDL_GPUShader *)a)->mod); }
void WSDL_ReleaseGPUShader(SDL_GPUDevice *d, SDL_GPUShader *s) { (void)d; if (!s) return; on_gpu(sh_release, s); free(s); }

/* ---- pipelines */
static WGPUBlendFactor bf(SDL_GPUBlendFactor f) {
	switch (f) {
	case SDL_GPU_BLENDFACTOR_ZERO: return WGPUBlendFactor_Zero; case SDL_GPU_BLENDFACTOR_ONE: return WGPUBlendFactor_One;
	case SDL_GPU_BLENDFACTOR_SRC_COLOR: return WGPUBlendFactor_Src; case SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR: return WGPUBlendFactor_OneMinusSrc;
	case SDL_GPU_BLENDFACTOR_DST_COLOR: return WGPUBlendFactor_Dst; case SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR: return WGPUBlendFactor_OneMinusDst;
	case SDL_GPU_BLENDFACTOR_SRC_ALPHA: return WGPUBlendFactor_SrcAlpha; case SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA: return WGPUBlendFactor_OneMinusSrcAlpha;
	case SDL_GPU_BLENDFACTOR_DST_ALPHA: return WGPUBlendFactor_DstAlpha; case SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA: return WGPUBlendFactor_OneMinusDstAlpha;
	case SDL_GPU_BLENDFACTOR_CONSTANT_COLOR: return WGPUBlendFactor_Constant; case SDL_GPU_BLENDFACTOR_ONE_MINUS_CONSTANT_COLOR: return WGPUBlendFactor_OneMinusConstant;
	case SDL_GPU_BLENDFACTOR_SRC_ALPHA_SATURATE: return WGPUBlendFactor_SrcAlphaSaturated; default: return WGPUBlendFactor_One;
	}
}
static WGPUBlendOperation bop(SDL_GPUBlendOp o) {
	switch (o) { case SDL_GPU_BLENDOP_SUBTRACT: return WGPUBlendOperation_Subtract; case SDL_GPU_BLENDOP_REVERSE_SUBTRACT: return WGPUBlendOperation_ReverseSubtract;
	case SDL_GPU_BLENDOP_MIN: return WGPUBlendOperation_Min; case SDL_GPU_BLENDOP_MAX: return WGPUBlendOperation_Max; default: return WGPUBlendOperation_Add; }
}
static WGPUStencilOperation sop(SDL_GPUStencilOp o) {
	switch (o) { case SDL_GPU_STENCILOP_ZERO: return WGPUStencilOperation_Zero; case SDL_GPU_STENCILOP_REPLACE: return WGPUStencilOperation_Replace;
	case SDL_GPU_STENCILOP_INCREMENT_AND_CLAMP: return WGPUStencilOperation_IncrementClamp; case SDL_GPU_STENCILOP_DECREMENT_AND_CLAMP: return WGPUStencilOperation_DecrementClamp;
	case SDL_GPU_STENCILOP_INVERT: return WGPUStencilOperation_Invert; case SDL_GPU_STENCILOP_INCREMENT_AND_WRAP: return WGPUStencilOperation_IncrementWrap;
	case SDL_GPU_STENCILOP_DECREMENT_AND_WRAP: return WGPUStencilOperation_DecrementWrap; default: return WGPUStencilOperation_Keep; }
}
static WGPUBindGroupLayout make_bgl(const BindInfo *res, WGPUShaderStage vis) {   /* a stage's textures, samplers and storage buffers */
	WGPUBindGroupLayoutEntry e[SAMPLER_OFFSET * 2]; int n = 0;
	for (int b = 0; b < SAMPLER_OFFSET * 2; b++) {
		const BindInfo *r = &res[b]; if (r->kind == B_NONE || r->kind == B_UNIFORM) continue;
		WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT; x.binding = (uint32_t)b; x.visibility = vis;
		if (r->kind == B_TEX) { x.texture.sampleType = r->st; x.texture.viewDimension = r->dim; }
		else if (r->kind == B_SAMPLER) x.sampler.type = r->sbt;
		else x.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
		e[n++] = x;
	}
	WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT; d.entryCount = (size_t)n; d.entries = e;
	return wgpuDeviceCreateBindGroupLayout(g.dev, &d);
}
static WGPUBindGroupLayout make_ubgl(uint32_t nubuf, WGPUShaderStage vis) {   /* a stage's uniform slots: the ring, dynamic offsets */
	WGPUBindGroupLayoutEntry e[UBO_SLOTS];
	for (uint32_t i = 0; i < nubuf; i++) { WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT; x.binding = i; x.visibility = vis;
		x.buffer.type = WGPUBufferBindingType_Uniform; x.buffer.hasDynamicOffset = 1; x.buffer.minBindingSize = 0; e[i] = x; }
	WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT; d.entryCount = nubuf; d.entries = e;
	return wgpuDeviceCreateBindGroupLayout(g.dev, &d);
}
static WGPUBindGroup make_ubg(WGPUBindGroupLayout l, uint32_t nubuf) {
	WGPUBindGroupEntry e[UBO_SLOTS];
	for (uint32_t i = 0; i < nubuf; i++) { WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT; x.binding = i; x.buffer = g.ring; x.offset = 0; x.size = UBO_BIND; e[i] = x; }
	WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT; d.layout = l; d.entryCount = nubuf; d.entries = e;
	return wgpuDeviceCreateBindGroup(g.dev, &d);
}
typedef struct { const SDL_GPUGraphicsPipelineCreateInfo *ci; SDL_GPUGraphicsPipeline *p; } PipeArgs;
static void pipe_create(void *a) {
	PipeArgs *x = a; const SDL_GPUGraphicsPipelineCreateInfo *ci = x->ci; SDL_GPUGraphicsPipeline *p = x->p;
	const SDL_GPUShader *vs = ci->vertex_shader, *fs = ci->fragment_shader;
	memcpy(p->res[0], vs->res, sizeof p->res[0]); memcpy(p->res[1], fs->res, sizeof p->res[1]);
	p->nubuf[0] = vs->nubuf; p->nubuf[1] = fs->nubuf;
	p->bgl[0] = make_bgl(vs->res, WGPUShaderStage_Vertex); p->bgl[1] = make_ubgl(vs->nubuf, WGPUShaderStage_Vertex);
	p->bgl[2] = make_bgl(fs->res, WGPUShaderStage_Fragment); p->bgl[3] = make_ubgl(fs->nubuf, WGPUShaderStage_Fragment);
	p->ubg[0] = make_ubg(p->bgl[1], vs->nubuf); p->ubg[1] = make_ubg(p->bgl[3], fs->nubuf);
	WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT; pld.bindGroupLayoutCount = 4; pld.bindGroupLayouts = p->bgl;
	WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(g.dev, &pld);

	WGPURenderPipelineDescriptor rd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
	rd.layout = layout;
	rd.vertex.module = vs->mod; rd.vertex.entryPoint = SV("main");
	const SDL_GPURasterizerState *rs = &ci->rasterizer_state;
	switch (ci->primitive_type) {
	case SDL_GPU_PRIMITIVETYPE_TRIANGLESTRIP: rd.primitive.topology = WGPUPrimitiveTopology_TriangleStrip; break;
	case SDL_GPU_PRIMITIVETYPE_LINELIST: rd.primitive.topology = WGPUPrimitiveTopology_LineList; break;
	case SDL_GPU_PRIMITIVETYPE_LINESTRIP: rd.primitive.topology = WGPUPrimitiveTopology_LineStrip; break;
	case SDL_GPU_PRIMITIVETYPE_POINTLIST: rd.primitive.topology = WGPUPrimitiveTopology_PointList; break;
	default: rd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
	}
	rd.primitive.cullMode = rs->cull_mode == SDL_GPU_CULLMODE_FRONT ? WGPUCullMode_Front : rs->cull_mode == SDL_GPU_CULLMODE_BACK ? WGPUCullMode_Back : WGPUCullMode_None;
	rd.primitive.frontFace = rs->front_face == SDL_GPU_FRONTFACE_CLOCKWISE ? WGPUFrontFace_CW : WGPUFrontFace_CCW;
	if (!rs->enable_depth_clip && has_feat(WGPUFeatureName_DepthClipControl)) rd.primitive.unclippedDepth = 1;
	const int tris = rd.primitive.topology == WGPUPrimitiveTopology_TriangleList || rd.primitive.topology == WGPUPrimitiveTopology_TriangleStrip;
	WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
	if (ci->target_info.has_depth_stencil_target) {
		const SDL_GPUDepthStencilState *z = &ci->depth_stencil_state;
		ds.format = wfmt(ci->target_info.depth_stencil_format);
		ds.depthWriteEnabled = z->enable_depth_test && z->enable_depth_write ? WGPUOptionalBool_True : WGPUOptionalBool_False;
		ds.depthCompare = z->enable_depth_test ? cmpf(z->compare_op) : WGPUCompareFunction_Always;
		if (z->enable_stencil_test && has_stencil(ds.format)) {
			ds.stencilFront = (WGPUStencilFaceState){ cmpf(z->front_stencil_state.compare_op), sop(z->front_stencil_state.fail_op), sop(z->front_stencil_state.depth_fail_op), sop(z->front_stencil_state.pass_op) };
			ds.stencilBack = (WGPUStencilFaceState){ cmpf(z->back_stencil_state.compare_op), sop(z->back_stencil_state.fail_op), sop(z->back_stencil_state.depth_fail_op), sop(z->back_stencil_state.pass_op) };
			ds.stencilReadMask = z->compare_mask; ds.stencilWriteMask = z->write_mask;
		} else { ds.stencilReadMask = 0; ds.stencilWriteMask = 0; }
		if (rs->enable_depth_bias && tris) { ds.depthBias = (int32_t)rs->depth_bias_constant_factor; ds.depthBiasSlopeScale = rs->depth_bias_slope_factor; ds.depthBiasClamp = rs->depth_bias_clamp; }
		rd.depthStencil = &ds;
	}
	rd.multisample.count = 1; rd.multisample.mask = ci->multisample_state.enable_mask ? ci->multisample_state.sample_mask : 0xFFFFFFFFu;
	rd.multisample.alphaToCoverageEnabled = ci->multisample_state.enable_alpha_to_coverage;
	WGPUColorTargetState ct[8]; WGPUBlendState bs[8];
	const uint32_t nct = ci->target_info.num_color_targets < 8 ? ci->target_info.num_color_targets : 8;
	for (uint32_t i = 0; i < nct; i++) {
		const SDL_GPUColorTargetDescription *c = &ci->target_info.color_target_descriptions[i];
		ct[i] = (WGPUColorTargetState)WGPU_COLOR_TARGET_STATE_INIT; ct[i].format = wfmt(c->format);
		ct[i].writeMask = c->blend_state.enable_color_write_mask ? (WGPUColorWriteMask)c->blend_state.color_write_mask : WGPUColorWriteMask_All;
		if (c->blend_state.enable_blend) {
			bs[i].color = (WGPUBlendComponent){ bop(c->blend_state.color_blend_op), bf(c->blend_state.src_color_blendfactor), bf(c->blend_state.dst_color_blendfactor) };
			bs[i].alpha = (WGPUBlendComponent){ bop(c->blend_state.alpha_blend_op), bf(c->blend_state.src_alpha_blendfactor), bf(c->blend_state.dst_alpha_blendfactor) };
			if (bs[i].color.operation == WGPUBlendOperation_Min || bs[i].color.operation == WGPUBlendOperation_Max) bs[i].color.srcFactor = bs[i].color.dstFactor = WGPUBlendFactor_One;
			if (bs[i].alpha.operation == WGPUBlendOperation_Min || bs[i].alpha.operation == WGPUBlendOperation_Max) bs[i].alpha.srcFactor = bs[i].alpha.dstFactor = WGPUBlendFactor_One;
			ct[i].blend = &bs[i];
		}
	}
	WGPUFragmentState fst = WGPU_FRAGMENT_STATE_INIT;
	fst.module = fs->mod; fst.entryPoint = SV("main"); fst.targetCount = nct; fst.targets = ct;
	rd.fragment = &fst;
	p->p = wgpuDeviceCreateRenderPipeline(g.dev, &rd);
	wgpuPipelineLayoutRelease(layout);
}
SDL_GPUGraphicsPipeline *WSDL_CreateGPUGraphicsPipeline(SDL_GPUDevice *d, const SDL_GPUGraphicsPipelineCreateInfo *ci) {
	(void)d;
	if (!ci->vertex_shader || !ci->fragment_shader) return 0;
	SDL_GPUGraphicsPipeline *p = calloc(1, sizeof *p);
	PipeArgs x = { ci, p }; on_gpu(pipe_create, &x);
	if (!p->p) { free(p); return 0; }
	return p;
}
static void pipe_release(void *a) {
	SDL_GPUGraphicsPipeline *p = a;
	wgpuRenderPipelineRelease(p->p);
	for (int i = 0; i < 4; i++) wgpuBindGroupLayoutRelease(p->bgl[i]);
	for (int i = 0; i < 2; i++) wgpuBindGroupRelease(p->ubg[i]);
}
void WSDL_ReleaseGPUGraphicsPipeline(SDL_GPUDevice *d, SDL_GPUGraphicsPipeline *p) { (void)d; if (!p) return; on_gpu(pipe_release, p); free(p); }

/* ---- command buffers: each call is recorded where it's made (its arguments copied), and the whole buffer is replayed on the
 * GPU thread at the submit: one trip there per command buffer, not one per call */
typedef struct Cmd_ { void (*fn)(void *); void *p; } Cmd;
static void *rec(SDL_GPUCommandBuffer *c, void (*fn)(void *), size_t size) {   /* a command's arguments, to fill in (calloc'd; the replay frees them) */
	if (c->ncmd == c->cap_cmd) { c->cap_cmd = c->cap_cmd ? 2 * c->cap_cmd : 256; c->cmd = realloc(c->cmd, sizeof *c->cmd * (size_t)c->cap_cmd); }
	void *p = calloc(1, size); c->cmd[c->ncmd].fn = fn; c->cmd[c->ncmd++].p = p;
	return p;
}
SDL_GPUCommandBuffer *WSDL_AcquireGPUCommandBuffer(SDL_GPUDevice *d) { (void)d; return calloc(1, sizeof(SDL_GPUCommandBuffer)); }
static void drop_later(SDL_GPUCommandBuffer *c, WGPUBuffer b) {
	if (c->ndrop == c->cap_drop) { c->cap_drop = c->cap_drop ? 2 * c->cap_drop : 16; c->drop = realloc(c->drop, sizeof *c->drop * (size_t)c->cap_drop); }
	c->drop[c->ndrop++] = b;
}
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUFence *f; } SubArgs;
static void fence_unref(SDL_GPUFence *f) { if (atomic_fetch_sub(&f->owners, 1) == 1) free(f); }
static void fence_step(SDL_GPUFence *f) {   /* one of the fence's waits done: the work, or a read-back */
	if (atomic_fetch_sub(&f->pending, 1) == 1) {
		const uint64_t lat = now_us() - f->t_submit; st.fences++; st.fence_lat_us += lat; if (lat > st.fence_lat_max) st.fence_lat_max = lat;
		atomic_store(&f->done, 1); emscripten_futex_wake((void *)&f->done, INT32_MAX); fence_unref(f); }
}
typedef struct { Readback r; SDL_GPUFence *f; } MapJob;
static void on_mapped(WGPUMapAsyncStatus s, WGPUStringView m, void *a, void *b) {
	(void)m; (void)b; MapJob *j = a; Readback *r = &j->r;
	if (s == WGPUMapAsyncStatus_Success) {
		const uint8_t *src = wgpuBufferGetConstMappedRange(r->buf, 0, (size_t)r->pitch * r->rows * r->depth);
		if (src) for (uint32_t z = 0; z < r->depth; z++) for (uint32_t y = 0; y < r->rows; y++)
			memcpy(r->dst + (size_t)z * r->dst_rows_per_layer * r->dst_pitch + (size_t)y * r->dst_pitch, src + ((size_t)z * r->rows + y) * r->pitch, r->row_bytes);
		wgpuBufferUnmap(r->buf);
	} else fprintf(stderr, "wgpu: a read-back failed (%d)\n", (int)s);
	wgpuBufferRelease(r->buf);
	if (j->f) fence_step(j->f);
	free(j);
}
static void on_done(WGPUQueueWorkDoneStatus s, WGPUStringView m, void *a, void *b) { (void)s; (void)m; (void)b; fence_step(a); }
static void cb_submit(void *a) {   /* (GPU thread) the recording replayed into an encoder, submitted */
	SubArgs *x = a; SDL_GPUCommandBuffer *c = x->c;
	const uint64_t t0 = now_us();
	c->enc = wgpuDeviceCreateCommandEncoder(g.dev, 0);
	for (int i = 0; i < c->ncmd; i++) { c->cmd[i].fn(c->cmd[i].p); free(c->cmd[i].p); }
	st.cmds += (uint64_t)c->ncmd; st.submits++; st.readbacks += (uint64_t)c->nrb;
	for (int i = 0; i < c->nrb; i++) st.rb_bytes += (uint64_t)c->rb[i].pitch * c->rb[i].rows * c->rb[i].depth;
	if (c->rp) { wgpuRenderPassEncoderEnd(c->rp); wgpuRenderPassEncoderRelease(c->rp); c->rp = 0; }
	WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(c->enc, 0);
	if (g.ring_at) wgpuQueueWriteBuffer(g.queue, g.ring, 0, g.ring_cpu, g.ring_at);   /* (every draw's uniforms, ahead of the work: one write, not one a draw) */
	wgpuQueueSubmit(g.queue, 1, &cmd);
	wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(c->enc);
	g.ring_at = 0;   /* (the ring's writes so far are queued ahead of the work that reads them) */
	if (x->f) { atomic_store(&x->f->pending, 1 + c->nrb); x->f->t_submit = now_us(); }
	for (int i = 0; i < c->nrb; i++) {
		MapJob *j = malloc(sizeof *j); j->r = c->rb[i]; j->f = x->f;
		wgpuBufferMapAsync(j->r.buf, WGPUMapMode_Read, 0, (size_t)j->r.pitch * j->r.rows * j->r.depth, (WGPUBufferMapCallbackInfo){ .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_mapped, .userdata1 = j });
	}
	if (x->f) wgpuQueueOnSubmittedWorkDone(g.queue, (WGPUQueueWorkDoneCallbackInfo){ .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_done, .userdata1 = x->f });
	for (int i = 0; i < c->ndrop; i++) { wgpuBufferDestroy(c->drop[i]); wgpuBufferRelease(c->drop[i]); }
	st.replay_us += now_us() - t0; st.binds += st_binds; st_binds = 0;
	stats_tick();
}
static void cb_free(SDL_GPUCommandBuffer *c) { free(c->rb); free(c->drop); free(c->cmd); free(c); }
static void cb_submit_async(void *a) { SubArgs *x = a; cb_submit(x); cb_free(x->c); free(x); }
/* the submit goes to the GPU thread without waiting for it (the calls after it reach that thread after it, in order). A fence
 * is waited on through its flag, so a wait made before the replay has even run just waits longer */
static void submit(SDL_GPUCommandBuffer *c, SDL_GPUFence *f) {
	SubArgs *x = malloc(sizeof *x); x->c = c; x->f = f;
	if (pthread_equal(pthread_self(), g.thr)) { cb_submit_async(x); return; }
	if (f) atomic_store(&f->pending, 1);   /* (not done until the replay sets the real count) */
	if (!emscripten_proxy_async(emscripten_proxy_get_system_queue(), g.thr, cb_submit_async, x)) { fprintf(stderr, "wgpu: a submit was refused\n"); cb_free(c); free(x); }
	st.proxies++;
}
bool WSDL_SubmitGPUCommandBuffer(SDL_GPUCommandBuffer *c) { submit(c, 0); return true; }
SDL_GPUFence *WSDL_SubmitGPUCommandBufferAndAcquireFence(SDL_GPUCommandBuffer *c) {
	SDL_GPUFence *f = calloc(1, sizeof *f); atomic_store(&f->owners, 2); submit(c, f); return f;
}
bool WSDL_QueryGPUFence(SDL_GPUDevice *d, SDL_GPUFence *f) { (void)d; return atomic_load(&f->done) != 0; }
bool WSDL_WaitForGPUFences(SDL_GPUDevice *d, bool all, SDL_GPUFence *const *f, Uint32 n) {
	(void)d;
	const uint64_t t0 = now_us();
	for (;;) {
		Uint32 done = 0;
		for (Uint32 i = 0; i < n; i++) done += atomic_load(&f[i]->done) != 0;
		if (all ? done == n : done > 0) { st.wait_us += now_us() - t0; return true; }
		for (Uint32 i = 0; i < n; i++) if (!atomic_load(&f[i]->done)) { emscripten_futex_wait((void *)&f[i]->done, 0, 50.0); break; }
	}
}
void WSDL_ReleaseGPUFence(SDL_GPUDevice *d, SDL_GPUFence *f) {
	(void)d; if (f) fence_unref(f);   /* (no wait: SDL lets a fence go before its work is done; the GPU side frees it then) */
}

/* ---- copy passes: uploads through mapped-at-creation staging buffers, so they keep their place in the command order; the
 * source bytes are copied when the upload is recorded (the transfer buffer may be written again before the submit) */
SDL_GPUCopyPass *WSDL_BeginGPUCopyPass(SDL_GPUCommandBuffer *c) { return (SDL_GPUCopyPass *)c; }
void WSDL_EndGPUCopyPass(SDL_GPUCopyPass *p) { (void)p; }
static WGPUBuffer staging(const void *data, uint32_t size, uint32_t row_bytes, uint32_t rows, uint32_t pitch, uint32_t src_pitch) {   /* (GPU thread) */
	WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = ((uint64_t)size + 3u) & ~3ull; bd.usage = WGPUBufferUsage_CopySrc | WGPUBufferUsage_MapWrite; bd.mappedAtCreation = 1;
	WGPUBuffer b = wgpuDeviceCreateBuffer(g.dev, &bd);
	st.uploads++; st.up_bytes += bd.size;
	uint8_t *m = wgpuBufferGetMappedRange(b, 0, (size_t)bd.size);
	if (m) { if (pitch == src_pitch) memcpy(m, data, size); else for (uint32_t y = 0; y < rows; y++) memcpy(m + (size_t)y * pitch, (const uint8_t *)data + (size_t)y * src_pitch, row_bytes); }
	wgpuBufferUnmap(b);
	return b;
}
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUTextureRegion dst; uint32_t src_pitch, src_rows; uint8_t *data; SDL_GPUBufferRegion bdst; } UpArgs;
static void up_tex(void *a) {
	UpArgs *x = a; SDL_GPUTexture *t = x->dst.texture;
	const int bc = is_bc(t->wfmt); const uint32_t bw = bc ? (x->dst.w + 3) / 4 : x->dst.w, bh = bc ? (x->dst.h + 3) / 4 : x->dst.h;
	const uint32_t row_bytes = bw * texel_bytes(t->wfmt), pitch = (row_bytes + 255u) & ~255u, d = x->dst.d ? x->dst.d : 1;
	for (uint32_t z = 0; z < d; z++) {
		WGPUBuffer s = staging(x->data + (size_t)z * x->src_rows * x->src_pitch, pitch * bh, row_bytes, bh, pitch, x->src_pitch);
		WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT; bi.buffer = s; bi.layout.bytesPerRow = pitch; bi.layout.rowsPerImage = bh;
		WGPUTexelCopyTextureInfo ti = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT; ti.texture = t->tex; ti.mipLevel = x->dst.mip_level;
		ti.origin = (WGPUOrigin3D){ x->dst.x, x->dst.y, t->type == SDL_GPU_TEXTURETYPE_3D ? x->dst.z + z : x->dst.layer + z };
		if (has_stencil(t->wfmt)) ti.aspect = WGPUTextureAspect_DepthOnly;
		WGPUExtent3D ext = { bc ? (x->dst.w + 3) & ~3u : x->dst.w, bc ? (x->dst.h + 3) & ~3u : x->dst.h, 1 };
		wgpuCommandEncoderCopyBufferToTexture(x->c->enc, &bi, &ti, &ext);
		drop_later(x->c, s);
	}
	free(x->data);
}
void WSDL_UploadToGPUTexture(SDL_GPUCopyPass *p, const SDL_GPUTextureTransferInfo *src, const SDL_GPUTextureRegion *dst, bool cycle) {
	(void)cycle; SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; SDL_GPUTexture *t = dst->texture;
	const int bc = is_bc(t->wfmt);
	const uint32_t ppr = src->pixels_per_row ? src->pixels_per_row : dst->w, rpl = src->rows_per_layer ? src->rows_per_layer : dst->h;
	const uint32_t tb = texel_bytes(t->wfmt), bh = bc ? (dst->h + 3) / 4 : dst->h, d = dst->d ? dst->d : 1;
	UpArgs *x = rec(c, up_tex, sizeof *x);
	x->c = c; x->dst = *dst; x->src_pitch = (bc ? (ppr + 3) / 4 : ppr) * tb; x->src_rows = bc ? (rpl + 3) / 4 : rpl;
	const size_t n = (size_t)(d - 1) * x->src_rows * x->src_pitch + (size_t)(bh - 1) * x->src_pitch + (size_t)(bc ? (dst->w + 3) / 4 : dst->w) * tb;
	x->data = malloc(n); memcpy(x->data, src->transfer_buffer->mem + src->offset, n);
}
static void up_buf(void *a) {
	UpArgs *x = a;
	const uint32_t size = (x->bdst.size + 3u) & ~3u;
	WGPUBuffer s = staging(x->data, x->bdst.size, 0, 0, 0, 0);
	wgpuCommandEncoderCopyBufferToBuffer(x->c->enc, s, 0, x->bdst.buffer->buf, x->bdst.offset, size);
	drop_later(x->c, s);
	free(x->data);
}
void WSDL_UploadToGPUBuffer(SDL_GPUCopyPass *p, const SDL_GPUTransferBufferLocation *src, const SDL_GPUBufferRegion *dst, bool cycle) {
	(void)cycle; SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p;
	UpArgs *x = rec(c, up_buf, sizeof *x); x->c = c; x->bdst = *dst;
	x->data = malloc(dst->size + 4u); memcpy(x->data, src->transfer_buffer->mem + src->offset, dst->size);
}
static void add_rb(SDL_GPUCommandBuffer *c, Readback r) {
	if (c->nrb == c->cap_rb) { c->cap_rb = c->cap_rb ? 2 * c->cap_rb : 8; c->rb = realloc(c->rb, sizeof *c->rb * (size_t)c->cap_rb); }
	c->rb[c->nrb++] = r;
}
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUTextureRegion src; SDL_GPUTextureTransferInfo dst; SDL_GPUBufferRegion bsrc; SDL_GPUTransferBufferLocation bdst; } DownArgs;
static void down_tex(void *a) {
	DownArgs *x = a; SDL_GPUTexture *t = x->src.texture;
	if (t->wfmt == WGPUTextureFormat_Depth24Plus || t->wfmt == WGPUTextureFormat_Depth24PlusStencil8) { static int n; if (n++ < 5) fprintf(stderr, "wgpu: depth24 can't be read back\n"); return; }
	const uint32_t tb = texel_bytes(t->wfmt), row_bytes = x->src.w * tb, pitch = (row_bytes + 255u) & ~255u, d = x->src.d ? x->src.d : 1;
	const uint32_t ppr = x->dst.pixels_per_row ? x->dst.pixels_per_row : x->src.w, rpl = x->dst.rows_per_layer ? x->dst.rows_per_layer : x->src.h;
	WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = (uint64_t)pitch * x->src.h * d; bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
	WGPUBuffer b = wgpuDeviceCreateBuffer(g.dev, &bd);
	WGPUTexelCopyTextureInfo ti = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT; ti.texture = t->tex; ti.mipLevel = x->src.mip_level;
	ti.origin = (WGPUOrigin3D){ x->src.x, x->src.y, t->type == SDL_GPU_TEXTURETYPE_3D ? x->src.z : x->src.layer };
	if (has_stencil(t->wfmt)) ti.aspect = WGPUTextureAspect_DepthOnly;
	WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT; bi.buffer = b; bi.layout.bytesPerRow = pitch; bi.layout.rowsPerImage = x->src.h;
	WGPUExtent3D ext = { x->src.w, x->src.h, d };
	wgpuCommandEncoderCopyTextureToBuffer(x->c->enc, &ti, &bi, &ext);
	add_rb(x->c, (Readback){ b, x->dst.transfer_buffer->mem + x->dst.offset, x->src.h, row_bytes, pitch, d, ppr * tb, rpl });
}
void WSDL_DownloadFromGPUTexture(SDL_GPUCopyPass *p, const SDL_GPUTextureRegion *src, const SDL_GPUTextureTransferInfo *dst) {
	SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; DownArgs *x = rec(c, down_tex, sizeof *x); x->c = c; x->src = *src; x->dst = *dst;
}
static void down_buf(void *a) {
	DownArgs *x = a; const uint32_t size = (x->bsrc.size + 3u) & ~3u;
	WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = size; bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
	WGPUBuffer b = wgpuDeviceCreateBuffer(g.dev, &bd);
	wgpuCommandEncoderCopyBufferToBuffer(x->c->enc, x->bsrc.buffer->buf, x->bsrc.offset, b, 0, size);
	add_rb(x->c, (Readback){ b, x->bdst.transfer_buffer->mem + x->bdst.offset, 1, x->bsrc.size, size, 1, size, 1 });
}
void WSDL_DownloadFromGPUBuffer(SDL_GPUCopyPass *p, const SDL_GPUBufferRegion *src, const SDL_GPUTransferBufferLocation *dst) {
	SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; DownArgs *x = rec(c, down_buf, sizeof *x); x->c = c; x->bsrc = *src; x->bdst = *dst;
}
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUTextureLocation s, d; Uint32 w, h, dd; } CopyArgs;
static void copy_tex(void *a) {
	CopyArgs *x = a;
	WGPUTexelCopyTextureInfo s = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT, d = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
	s.texture = x->s.texture->tex; s.mipLevel = x->s.mip_level; s.origin = (WGPUOrigin3D){ x->s.x, x->s.y, x->s.texture->type == SDL_GPU_TEXTURETYPE_3D ? x->s.z : x->s.layer };
	d.texture = x->d.texture->tex; d.mipLevel = x->d.mip_level; d.origin = (WGPUOrigin3D){ x->d.x, x->d.y, x->d.texture->type == SDL_GPU_TEXTURETYPE_3D ? x->d.z : x->d.layer };
	WGPUExtent3D ext = { x->w, x->h, x->dd ? x->dd : 1 };
	wgpuCommandEncoderCopyTextureToTexture(x->c->enc, &s, &d, &ext);
}
void WSDL_CopyGPUTextureToTexture(SDL_GPUCopyPass *p, const SDL_GPUTextureLocation *s, const SDL_GPUTextureLocation *d, Uint32 w, Uint32 h, Uint32 dd, bool cycle) {
	(void)cycle; SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; CopyArgs *x = rec(c, copy_tex, sizeof *x); x->c = c; x->s = *s; x->d = *d; x->w = w; x->h = h; x->dd = dd;
}

/* ---- render passes */
static WGPULoadOp lop(SDL_GPULoadOp o) { return o == SDL_GPU_LOADOP_CLEAR ? WGPULoadOp_Clear : WGPULoadOp_Load; }   /* (DONT_CARE keeps it: cheaper to be right) */
static WGPUStoreOp stop_(SDL_GPUStoreOp o) { return o == SDL_GPU_STOREOP_DONT_CARE ? WGPUStoreOp_Discard : WGPUStoreOp_Store; }
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUColorTargetInfo ct[8]; Uint32 n; int has_ds; SDL_GPUDepthStencilTargetInfo ds; } PassArgs;
static void pass_begin(void *a) {
	PassArgs *x = a; SDL_GPUCommandBuffer *c = x->c;
	if (c->rp) { wgpuRenderPassEncoderEnd(c->rp); wgpuRenderPassEncoderRelease(c->rp); c->rp = 0; }
	WGPURenderPassColorAttachment ca[8]; WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
	c->rt_w = c->rt_h = 0;
	for (Uint32 i = 0; i < x->n; i++) {
		const SDL_GPUColorTargetInfo *t = &x->ct[i];
		ca[i] = (WGPURenderPassColorAttachment)WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
		ca[i].view = render_view(t->texture, t->mip_level, t->layer_or_depth_plane);
		ca[i].loadOp = lop(t->load_op); ca[i].storeOp = stop_(t->store_op);
		ca[i].clearValue = (WGPUColor){ t->clear_color.r, t->clear_color.g, t->clear_color.b, t->clear_color.a };
		if (!c->rt_w) { c->rt_w = t->texture->w >> t->mip_level; c->rt_h = t->texture->h >> t->mip_level; }
	}
	WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT; rp.colorAttachmentCount = x->n; rp.colorAttachments = ca;
	if (x->has_ds) {
		SDL_GPUTexture *t = x->ds.texture;
		da.view = render_view(t, x->ds.mip_level, x->ds.layer);
		da.depthLoadOp = lop(x->ds.load_op); da.depthStoreOp = stop_(x->ds.store_op); da.depthClearValue = x->ds.clear_depth;
		if (has_stencil(t->wfmt)) { da.stencilLoadOp = lop(x->ds.stencil_load_op); da.stencilStoreOp = stop_(x->ds.stencil_store_op); da.stencilClearValue = x->ds.clear_stencil; }
		rp.depthStencilAttachment = &da;
		if (!c->rt_w) { c->rt_w = t->w; c->rt_h = t->h; }
	}
	c->rp = wgpuCommandEncoderBeginRenderPass(c->enc, &rp);
	c->pipe = 0; memset(c->smp, 0, sizeof c->smp); memset(c->sbuf, 0, sizeof c->sbuf); c->res_dirty[0] = c->res_dirty[1] = 1; c->ubo_dirty[0] = c->ubo_dirty[1] = 1;
}
SDL_GPURenderPass *WSDL_BeginGPURenderPass(SDL_GPUCommandBuffer *c, const SDL_GPUColorTargetInfo *ct, Uint32 n, const SDL_GPUDepthStencilTargetInfo *ds) {
	PassArgs *x = rec(c, pass_begin, sizeof *x); x->c = c; x->n = n < 8 ? n : 8;
	for (Uint32 i = 0; i < x->n; i++) x->ct[i] = ct[i];
	if (ds && ds->texture) { x->has_ds = 1; x->ds = *ds; }
	return (SDL_GPURenderPass *)c;
}
static void pass_end(void *a) { SDL_GPUCommandBuffer *c = *(SDL_GPUCommandBuffer **)a; if (c->rp) { wgpuRenderPassEncoderEnd(c->rp); wgpuRenderPassEncoderRelease(c->rp); c->rp = 0; } }
void WSDL_EndGPURenderPass(SDL_GPURenderPass *p) { SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; *(SDL_GPUCommandBuffer **)rec(c, pass_end, sizeof c) = c; }
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUGraphicsPipeline *p; } PipeBind;
static void bind_pipe(void *a) { PipeBind *x = a; SDL_GPUCommandBuffer *c = x->c; c->pipe = x->p; if (c->rp) wgpuRenderPassEncoderSetPipeline(c->rp, c->pipe->p); c->res_dirty[0] = c->res_dirty[1] = 1; c->ubo_dirty[0] = c->ubo_dirty[1] = 1; }
void WSDL_BindGPUGraphicsPipeline(SDL_GPURenderPass *p, SDL_GPUGraphicsPipeline *pipe) { SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; PipeBind *x = rec(c, bind_pipe, sizeof *x); x->c = c; x->p = pipe; }
typedef struct { SDL_GPUCommandBuffer *c; float v[6]; int kind; } StateArgs;
static void set_state(void *a) {
	StateArgs *x = a; SDL_GPUCommandBuffer *c = x->c;
	if (!c->rp) return;
	if (x->kind == 0) {   /* viewport, clamped to the target as WebGPU requires */
		float vx = x->v[0], vy = x->v[1], vw = x->v[2], vh = x->v[3];
		if (vx < 0) { vw += vx; vx = 0; } if (vy < 0) { vh += vy; vy = 0; }
		if (c->rt_w && vx + vw > c->rt_w) vw = c->rt_w - vx; if (c->rt_h && vy + vh > c->rt_h) vh = c->rt_h - vy;
		if (vw < 0) vw = 0; if (vh < 0) vh = 0;
		wgpuRenderPassEncoderSetViewport(c->rp, vx, vy, vw, vh, x->v[4], x->v[5]);
	} else if (x->kind == 1) {
		int32_t sx = (int32_t)x->v[0], sy = (int32_t)x->v[1], sw = (int32_t)x->v[2], sh = (int32_t)x->v[3];
		if (sx < 0) { sw += sx; sx = 0; } if (sy < 0) { sh += sy; sy = 0; }
		if (sx > (int32_t)c->rt_w) sx = (int32_t)c->rt_w; if (sy > (int32_t)c->rt_h) sy = (int32_t)c->rt_h;
		if (sx + sw > (int32_t)c->rt_w) sw = (int32_t)c->rt_w - sx; if (sy + sh > (int32_t)c->rt_h) sh = (int32_t)c->rt_h - sy;
		if (sw < 0) sw = 0; if (sh < 0) sh = 0;
		wgpuRenderPassEncoderSetScissorRect(c->rp, (uint32_t)sx, (uint32_t)sy, (uint32_t)sw, (uint32_t)sh);
	} else wgpuRenderPassEncoderSetStencilReference(c->rp, (uint32_t)x->v[0]);
}
static void state(SDL_GPURenderPass *p, int kind, float a, float b, float cc, float d, float e, float f) {
	SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; StateArgs *x = rec(c, set_state, sizeof *x);
	x->c = c; x->kind = kind; x->v[0] = a; x->v[1] = b; x->v[2] = cc; x->v[3] = d; x->v[4] = e; x->v[5] = f;
}
void WSDL_SetGPUViewport(SDL_GPURenderPass *p, const SDL_GPUViewport *v) { state(p, 0, v->x, v->y, v->w, v->h, v->min_depth, v->max_depth); }
void WSDL_SetGPUScissor(SDL_GPURenderPass *p, const SDL_Rect *r) { state(p, 1, (float)r->x, (float)r->y, (float)r->w, (float)r->h, 0, 0); }
void WSDL_SetGPUStencilReference(SDL_GPURenderPass *p, Uint8 ref) { state(p, 2, ref, 0, 0, 0, 0, 0); }

/* bindings and uniforms: recorded too, and kept on the command buffer at the replay until a draw makes them bind groups */
typedef struct { SDL_GPUCommandBuffer *c; int st, kind; Uint32 first, n; SDL_GPUTextureSamplerBinding smp[MAX_SLOTS]; SDL_GPUBuffer *buf[MAX_SLOTS]; } BindArgs;
static void set_binds(void *a) {
	BindArgs *x = a; SDL_GPUCommandBuffer *c = x->c;
	for (Uint32 i = 0; i < x->n && x->first + i < MAX_SLOTS; i++) { if (x->kind) c->sbuf[x->st][x->first + i] = x->buf[i]; else c->smp[x->st][x->first + i] = x->smp[i]; }
	c->res_dirty[x->st] = 1;
}
static void binds(SDL_GPURenderPass *p, int st, int kind, Uint32 first, const SDL_GPUTextureSamplerBinding *smp, SDL_GPUBuffer *const *buf, Uint32 n) {
	SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; BindArgs *x = rec(c, set_binds, sizeof *x);
	x->c = c; x->st = st; x->kind = kind; x->first = first; x->n = n < MAX_SLOTS ? n : MAX_SLOTS;
	for (Uint32 i = 0; i < x->n; i++) { if (kind) x->buf[i] = buf[i]; else x->smp[i] = smp[i]; }
}
void WSDL_BindGPUVertexSamplers(SDL_GPURenderPass *p, Uint32 first, const SDL_GPUTextureSamplerBinding *b, Uint32 n) { binds(p, 0, 0, first, b, 0, n); }
void WSDL_BindGPUFragmentSamplers(SDL_GPURenderPass *p, Uint32 first, const SDL_GPUTextureSamplerBinding *b, Uint32 n) { binds(p, 1, 0, first, b, 0, n); }
void WSDL_BindGPUVertexStorageBuffers(SDL_GPURenderPass *p, Uint32 first, SDL_GPUBuffer *const *b, Uint32 n) { binds(p, 0, 1, first, 0, b, n); }
void WSDL_BindGPUFragmentStorageBuffers(SDL_GPURenderPass *p, Uint32 first, SDL_GPUBuffer *const *b, Uint32 n) { binds(p, 1, 1, first, 0, b, n); }
typedef struct { SDL_GPUCommandBuffer *c; int st; Uint32 slot, len; uint8_t d[]; } UboArgs;
static void set_ubo(void *a) { UboArgs *x = a; SDL_GPUCommandBuffer *c = x->c; memcpy(c->ubo[x->st][x->slot], x->d, x->len); c->ubo_len[x->st][x->slot] = x->len; c->ubo_dirty[x->st] = 1; }
static void push_ubo(SDL_GPUCommandBuffer *c, int st, Uint32 slot, const void *d, Uint32 len) {
	if (slot >= UBO_SLOTS) return; if (len > UBO_BIND) len = UBO_BIND;
	UboArgs *x = rec(c, set_ubo, sizeof *x + len); x->c = c; x->st = st; x->slot = slot; x->len = len; memcpy(x->d, d, len);
}
void WSDL_PushGPUVertexUniformData(SDL_GPUCommandBuffer *c, Uint32 slot, const void *d, Uint32 len) { push_ubo(c, 0, slot, d, len); }
void WSDL_PushGPUFragmentUniformData(SDL_GPUCommandBuffer *c, Uint32 slot, const void *d, Uint32 len) { push_ubo(c, 1, slot, d, len); }
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUBuffer *b; WGPUIndexFormat f; Uint32 off; } IndexBind;
static void bind_index(void *a) { IndexBind *x = a; if (x->c->rp) wgpuRenderPassEncoderSetIndexBuffer(x->c->rp, x->b->buf, x->f, x->off, x->b->size - x->off); }
void WSDL_BindGPUIndexBuffer(SDL_GPURenderPass *p, const SDL_GPUBufferBinding *b, SDL_GPUIndexElementSize sz) {
	SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; IndexBind *x = rec(c, bind_index, sizeof *x);
	x->c = c; x->b = b->buffer; x->f = sz == SDL_GPU_INDEXELEMENTSIZE_32BIT ? WGPUIndexFormat_Uint32 : WGPUIndexFormat_Uint16; x->off = b->offset;
}

static void flush_binds(SDL_GPUCommandBuffer *c) {   /* (GPU thread) the bind groups the next draw needs */
	SDL_GPUGraphicsPipeline *p = c->pipe; if (!p) return;
	for (int st = 0; st < 2; st++) {
		if (c->res_dirty[st]) {
			WGPUBindGroupEntry e[SAMPLER_OFFSET * 2]; int n = 0; uint32_t key[SAMPLER_OFFSET * 2 * 2];
			int nsmp = 0; for (int k = 0; k < SAMPLER_OFFSET; k++) if (p->res[st][k].kind == B_TEX) nsmp = k + 1;   /* (storage buffers follow the samplers' bindings: usse_spirv.c, SDL_GPU's order) */
			for (int b = 0; b < SAMPLER_OFFSET * 2; b++) {
				const BindInfo *r = &p->res[st][b]; if (r->kind == B_NONE || r->kind == B_UNIFORM) continue;
				WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT; x.binding = (uint32_t)b;
				uint32_t uid;
				if (r->kind == B_TEX) { SDL_GPUTexture *t = b < MAX_SLOTS ? c->smp[st][b].texture : 0; if (!t) goto skip; x.textureView = t->view; uid = t->uid; }
				else if (r->kind == B_SAMPLER) { SDL_GPUSampler *s = b - SAMPLER_OFFSET >= 0 && b - SAMPLER_OFFSET < MAX_SLOTS ? c->smp[st][b - SAMPLER_OFFSET].sampler : 0; if (!s) goto skip; x.sampler = s->s; uid = s->uid; }
				else { const int slot = b - nsmp; SDL_GPUBuffer *sb = slot >= 0 && slot < MAX_SLOTS ? c->sbuf[st][slot] : 0; if (!sb) goto skip; x.buffer = sb->buf; x.offset = 0; x.size = WGPU_WHOLE_SIZE; uid = sb->uid; }
				key[2 * n] = (uint32_t)b; key[2 * n + 1] = uid;
				e[n++] = x;
				continue;
			skip: { static int said; if (said++ < 10) fprintf(stderr, "wgpu: draw without its binding %d (stage %d)\n", b, st); }
				return;
			}
			uint32_t h = (uint32_t)(uintptr_t)p->bgl[st * 2] * 2654435761u;
			for (int i = 0; i < 2 * n; i++) h = (h ^ key[i]) * 16777619u;
			h %= BG_CACHE;
			WGPUBindGroup bg;
			if (bgc[h].bg && bgc[h].l == p->bgl[st * 2] && bgc[h].n == (uint32_t)n && !memcmp(bgc[h].key, key, sizeof key[0] * 2 * (size_t)n)) bg = bgc[h].bg;
			else {
				WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT; d.layout = p->bgl[st * 2]; d.entryCount = (size_t)n; d.entries = e;
				bg = wgpuDeviceCreateBindGroup(g.dev, &d); st_binds++;
				if (bgc[h].bg) wgpuBindGroupRelease(bgc[h].bg);
				bgc[h].bg = bg; bgc[h].l = p->bgl[st * 2]; bgc[h].n = (uint32_t)n; memcpy(bgc[h].key, key, sizeof key[0] * 2 * (size_t)n);
			}
			wgpuRenderPassEncoderSetBindGroup(c->rp, (uint32_t)st * 2, bg, 0, 0);
			c->res_dirty[st] = 0;
		}
		if (c->ubo_dirty[st]) {
			uint32_t offs[UBO_SLOTS];
			for (uint32_t s = 0; s < p->nubuf[st]; s++) {
				if (g.ring_at + UBO_BIND > RING_SIZE) { static int said; if (!said++) fprintf(stderr, "wgpu: the uniform ring went round within a command buffer\n"); g.ring_at = 0; }
				offs[s] = g.ring_at;
				const uint32_t len = (c->ubo_len[st][s] + 3u) & ~3u;
				if (len) memcpy(g.ring_cpu + g.ring_at, c->ubo[st][s], len);
				g.ring_at += UBO_BIND;   /* (256-aligned: the dynamic offset's rule) */
			}
			wgpuRenderPassEncoderSetBindGroup(c->rp, (uint32_t)st * 2 + 1, p->ubg[st], p->nubuf[st], offs);
			c->ubo_dirty[st] = 0;
		}
	}
}
typedef struct { SDL_GPUCommandBuffer *c; Uint32 n, inst, first, first_inst; Sint32 vofs; int indexed; } DrawArgs;
static void draw(void *a) {
	DrawArgs *x = a; SDL_GPUCommandBuffer *c = x->c;
	if (!c->pipe || !c->rp) return;
	flush_binds(c);
	if (c->res_dirty[0] || c->res_dirty[1]) return;   /* (a binding was missing: the draw is skipped) */
	if (x->indexed) wgpuRenderPassEncoderDrawIndexed(c->rp, x->n, x->inst, x->first, x->vofs, x->first_inst);
	else wgpuRenderPassEncoderDraw(c->rp, x->n, x->inst, x->first, x->first_inst);
}
static void draws(SDL_GPURenderPass *p, Uint32 n, Uint32 inst, Uint32 first, Uint32 first_inst, Sint32 vofs, int indexed) {
	SDL_GPUCommandBuffer *c = (SDL_GPUCommandBuffer *)p; DrawArgs *x = rec(c, draw, sizeof *x);
	*x = (DrawArgs){ c, n, inst, first, first_inst, vofs, indexed };
}
void WSDL_DrawGPUPrimitives(SDL_GPURenderPass *p, Uint32 nv, Uint32 ni, Uint32 fv, Uint32 fi) { draws(p, nv, ni, fv, fi, 0, 0); }
void WSDL_DrawGPUIndexedPrimitives(SDL_GPURenderPass *p, Uint32 n, Uint32 ni, Uint32 fi, Sint32 vo, Uint32 fin) { draws(p, n, ni, fi, fin, vo, 1); }

/* ---- blits and mipmaps: a full-screen triangle sampling the source */
static const char blit_wgsl[] =
	"struct VO { @builtin(position) p : vec4f, @location(0) uv : vec2f };\n"
	"struct R { r : vec4f };\n"
	"@group(0) @binding(0) var t : texture_2d<f32>;\n"
	"@group(0) @binding(1) var s : sampler;\n"
	"@group(0) @binding(2) var<uniform> r : R;\n"
	"@vertex fn vs(@builtin(vertex_index) i : u32) -> VO {\n"
	"  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));\n"
	"  var o : VO; o.p = vec4f(q * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0); o.uv = r.r.xy + q * r.r.zw; return o;\n"
	"}\n"
	"@fragment fn fs(v : VO) -> @location(0) vec4f { return textureSampleLevel(t, s, v.uv, 0.0); }\n";
static WGPURenderPipeline blit_pipe(WGPUTextureFormat f) {
	for (int i = 0; i < g.nblit; i++) if (g.blit_p[i].f == f) return g.blit_p[i].p;
	if (!g.blit_mod) {
		WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT; src.code = SV(blit_wgsl);
		WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT; md.nextInChain = &src.chain;
		g.blit_mod = wgpuDeviceCreateShaderModule(g.dev, &md);
		for (int k = 0; k < 2; k++) { WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT; sd.magFilter = sd.minFilter = k ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest; g.blit_smp[k] = wgpuDeviceCreateSampler(g.dev, &sd); }
	}
	WGPURenderPipelineDescriptor rd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
	rd.vertex.module = g.blit_mod; rd.vertex.entryPoint = SV("vs");
	WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT; ct.format = f;
	WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT; fs.module = g.blit_mod; fs.entryPoint = SV("fs"); fs.targetCount = 1; fs.targets = &ct;
	rd.fragment = &fs;
	WGPURenderPipeline p = wgpuDeviceCreateRenderPipeline(g.dev, &rd);   /* (layout auto) */
	if (g.nblit < 16) { g.blit_p[g.nblit].f = f; g.blit_p[g.nblit++].p = p; }
	return p;
}
static void blit_view(WGPUCommandEncoder enc, SDL_GPUTexture *src, uint32_t slevel, uint32_t slayer, const float uv[4], WGPUTextureView dview, WGPUTextureFormat dfmt,
                      uint32_t dx, uint32_t dy, uint32_t dw, uint32_t dh, int linear, int clear, const float cc[4]) {
	WGPURenderPipeline p = blit_pipe(dfmt);
	WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT; vd.dimension = WGPUTextureViewDimension_2D; vd.baseMipLevel = slevel; vd.mipLevelCount = 1; vd.baseArrayLayer = slayer; vd.arrayLayerCount = 1;
	WGPUTextureView sv = wgpuTextureCreateView(src->tex, &vd);
	WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = 16; bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst; bd.mappedAtCreation = 1;
	WGPUBuffer ub = wgpuDeviceCreateBuffer(g.dev, &bd); memcpy(wgpuBufferGetMappedRange(ub, 0, 16), uv, 16); wgpuBufferUnmap(ub);
	WGPUBindGroupEntry e[3] = { WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT };
	e[0].binding = 0; e[0].textureView = sv; e[1].binding = 1; e[1].sampler = g.blit_smp[linear]; e[2].binding = 2; e[2].buffer = ub; e[2].size = 16;
	WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT; bgd.layout = wgpuRenderPipelineGetBindGroupLayout(p, 0); bgd.entryCount = 3; bgd.entries = e;
	WGPUBindGroup bg = wgpuDeviceCreateBindGroup(g.dev, &bgd);
	WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT; ca.view = dview;
	ca.loadOp = clear ? WGPULoadOp_Clear : WGPULoadOp_Load; ca.storeOp = WGPUStoreOp_Store; if (cc) ca.clearValue = (WGPUColor){ cc[0], cc[1], cc[2], cc[3] };
	WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT; rp.colorAttachmentCount = 1; rp.colorAttachments = &ca;
	WGPURenderPassEncoder pe = wgpuCommandEncoderBeginRenderPass(enc, &rp);
	wgpuRenderPassEncoderSetPipeline(pe, p); wgpuRenderPassEncoderSetBindGroup(pe, 0, bg, 0, 0);
	wgpuRenderPassEncoderSetViewport(pe, (float)dx, (float)dy, (float)dw, (float)dh, 0, 1);
	wgpuRenderPassEncoderDraw(pe, 3, 1, 0, 0);
	wgpuRenderPassEncoderEnd(pe); wgpuRenderPassEncoderRelease(pe);
	wgpuBindGroupLayoutRelease(bgd.layout); wgpuBindGroupRelease(bg); wgpuTextureViewRelease(sv); wgpuBufferRelease(ub);
}
static void blit_one(WGPUCommandEncoder enc, SDL_GPUTexture *src, uint32_t slevel, uint32_t slayer, const float uv[4], SDL_GPUTexture *dst, uint32_t dlevel, uint32_t dlayer,
                     uint32_t dx, uint32_t dy, uint32_t dw, uint32_t dh, int linear, int clear, const float cc[4]) {
	blit_view(enc, src, slevel, slayer, uv, render_view(dst, dlevel, dlayer), dst->wfmt, dx, dy, dw, dh, linear, clear, cc);
}
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUBlitInfo b; } BlitArgs;
static void blit(void *a) {
	BlitArgs *x = a; const SDL_GPUBlitInfo *b = &x->b; SDL_GPUTexture *s = b->source.texture, *d = b->destination.texture;
	if (x->c->rp) { wgpuRenderPassEncoderEnd(x->c->rp); wgpuRenderPassEncoderRelease(x->c->rp); x->c->rp = 0; }
	const float sw = (float)(s->w >> b->source.mip_level ? s->w >> b->source.mip_level : 1), sh = (float)(s->h >> b->source.mip_level ? s->h >> b->source.mip_level : 1);
	float uv[4] = { b->source.x / sw, b->source.y / sh, b->source.w / sw, b->source.h / sh };
	if (b->flip_mode & SDL_FLIP_HORIZONTAL) { uv[0] += uv[2]; uv[2] = -uv[2]; }
	if (b->flip_mode & SDL_FLIP_VERTICAL) { uv[1] += uv[3]; uv[3] = -uv[3]; }
	const float cc[4] = { b->clear_color.r, b->clear_color.g, b->clear_color.b, b->clear_color.a };
	blit_one(x->c->enc, s, b->source.mip_level, b->source.layer_or_depth_plane, uv, d, b->destination.mip_level, b->destination.layer_or_depth_plane,
	         b->destination.x, b->destination.y, b->destination.w, b->destination.h, b->filter == SDL_GPU_FILTER_LINEAR, b->load_op == SDL_GPU_LOADOP_CLEAR, cc);
}
void WSDL_BlitGPUTexture(SDL_GPUCommandBuffer *c, const SDL_GPUBlitInfo *b) { BlitArgs *x = rec(c, blit, sizeof *x); x->c = c; x->b = *b; }
typedef struct { SDL_GPUCommandBuffer *c; SDL_GPUTexture *t; } MipArgs;
static void mips(void *a) {
	MipArgs *x = a; SDL_GPUTexture *t = x->t; const float uv[4] = { 0, 0, 1, 1 };
	const uint32_t layers = t->type == SDL_GPU_TEXTURETYPE_3D ? 1 : t->layers;
	for (uint32_t l = 0; l < layers; l++) for (uint32_t m = 1; m < t->levels; m++) {
		uint32_t w = t->w >> m, h = t->h >> m; if (!w) w = 1; if (!h) h = 1;
		blit_one(x->c->enc, t, m - 1, l, uv, t, m, l, 0, 0, w, h, 1, 0, 0);
	}
}
void WSDL_GenerateMipmapsForGPUTexture(SDL_GPUCommandBuffer *c, SDL_GPUTexture *t) { MipArgs *x = rec(c, mips, sizeof *x); x->c = c; x->t = t; }

/* ---- the frame to the page without a read-back (wgpu_present.js): gfx_gpu.c hands over its finished frame's texture */
void wsdl_canvas(int w, int h);
void wsdl_post_frame(WGPUDevice d);
int wsdl_frame_busy(void);
static struct { WGPUSurface s; uint32_t w, h; WGPUTextureFormat f; } pres;
typedef struct { SDL_GPUTexture *t; uint32_t w, h; } PresArgs;
static void present(void *a) {
	PresArgs *x = a;
	if (wsdl_frame_busy()) return;   /* (the last frame isn't on the page yet: this one is dropped) */
	if (!pres.s || pres.w != x->w || pres.h != x->h) {
		wsdl_canvas((int)x->w, (int)x->h);
		if (!pres.s) {
			WGPUEmscriptenSurfaceSourceCanvasHTMLSelector sel = WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT; sel.selector = SV("#wgpu-frame");
			WGPUSurfaceDescriptor sd = WGPU_SURFACE_DESCRIPTOR_INIT; sd.nextInChain = &sel.chain;
			pres.s = wgpuInstanceCreateSurface(g.inst, &sd);
			WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT; wgpuSurfaceGetCapabilities(pres.s, g.adapter, &caps);
			pres.f = caps.formatCount ? caps.formats[0] : WGPUTextureFormat_BGRA8Unorm; wgpuSurfaceCapabilitiesFreeMembers(caps);
		}
		WGPUSurfaceConfiguration sc = WGPU_SURFACE_CONFIGURATION_INIT; sc.device = g.dev; sc.format = pres.f; sc.usage = WGPUTextureUsage_RenderAttachment;
		sc.width = x->w; sc.height = x->h; sc.alphaMode = WGPUCompositeAlphaMode_Opaque; sc.presentMode = WGPUPresentMode_Fifo;
		wgpuSurfaceConfigure(pres.s, &sc); pres.w = x->w; pres.h = x->h;
	}
	WGPUSurfaceTexture stx = WGPU_SURFACE_TEXTURE_INIT; wgpuSurfaceGetCurrentTexture(pres.s, &stx);
	if (!stx.texture) return;
	WGPUTextureView v = wgpuTextureCreateView(stx.texture, 0);
	WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g.dev, 0);
	const float uv[4] = { 0, 0, (float)x->w / (float)x->t->w, (float)x->h / (float)x->t->h };
	static const float red[4] = { 1, 0, 0, 1 }; const int dbg = getenv("RECOMP_WEB_PRESENT_DEBUG") != 0;
	blit_view(enc, x->t, 0, 0, uv, v, pres.f, 0, 0, dbg ? x->w / 2 : x->w, x->h, 0, 1, red);   /* (RECOMP_WEB_PRESENT_DEBUG: the left half only, over red) */
	WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, 0); wgpuQueueSubmit(g.queue, 1, &cmd);
	wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc); wgpuTextureViewRelease(v); wgpuTextureRelease(stx.texture);
	wsdl_post_frame(g.dev);
}
/* the default: the frame copied to a mappable buffer and read back asynchronously -- the game goes on, and the page gets the
 * frame when the map comes back (a frame finished while one is on its way is dropped) */
void web_show_rgba(const uint8_t *src, uint32_t w, uint32_t h, uint32_t pitch);   /* window.c */
static struct { WGPUBuffer b; uint32_t w, h, pitch, size; _Atomic int busy; } rbp;
static void on_frame_mapped(WGPUMapAsyncStatus s, WGPUStringView m, void *a, void *b) {
	(void)m; (void)a; (void)b;
	if (s == WGPUMapAsyncStatus_Success) {
		const uint8_t *p = wgpuBufferGetConstMappedRange(rbp.b, 0, rbp.size);
		if (p) web_show_rgba(p, rbp.w, rbp.h, rbp.pitch);
		wgpuBufferUnmap(rbp.b);
	}
	atomic_store(&rbp.busy, 0);
}
static void present_rb(void *a) {
	PresArgs *x = a;
	if (atomic_load(&rbp.busy) || texel_bytes(x->t->wfmt) != 4) return;
	const uint32_t pitch = (x->w * 4 + 255u) & ~255u, size = pitch * x->h;
	if (!rbp.b || rbp.size < size) {
		if (rbp.b) { wgpuBufferDestroy(rbp.b); wgpuBufferRelease(rbp.b); }
		WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = size; bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
		rbp.b = wgpuDeviceCreateBuffer(g.dev, &bd);
	}
	rbp.w = x->w; rbp.h = x->h; rbp.pitch = pitch; rbp.size = size;
	WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g.dev, 0);
	WGPUTexelCopyTextureInfo ti = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT; ti.texture = x->t->tex;
	WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT; bi.buffer = rbp.b; bi.layout.bytesPerRow = pitch; bi.layout.rowsPerImage = x->h;
	WGPUExtent3D ext = { x->w, x->h, 1 };
	wgpuCommandEncoderCopyTextureToBuffer(enc, &ti, &bi, &ext);
	WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, 0); wgpuQueueSubmit(g.queue, 1, &cmd);
	wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc);
	atomic_store(&rbp.busy, 1);
	wgpuBufferMapAsync(rbp.b, WGPUMapMode_Read, 0, size, (WGPUBufferMapCallbackInfo){ .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_frame_mapped });
}
/* the frame on the page, from the GPU (gfx_gpu.c's headless present on the web): 1 if it went, 0 for the read-back path.
 * RECOMP_WEB_PRESENT=canvas: through an OffscreenCanvas instead (no read-back; came out empty in a headless Chromium without a
 * GPU, untried with one); =0: gfx_gpu.c's own path (the game waits for each frame's read-back) */
int WSDL_web_present(void *tex, uint32_t w, uint32_t h) {
	static int mode = -1; if (mode < 0) { const char *e = getenv("RECOMP_WEB_PRESENT"); mode = !e ? 1 : !strcmp(e, "canvas") ? 2 : *e != '0'; }
	if (!mode || !tex || !g.dev) return 0;
	PresArgs x = { tex, w, h }; on_gpu(mode == 2 ? present : present_rb, &x);
	return 1;
}
#endif

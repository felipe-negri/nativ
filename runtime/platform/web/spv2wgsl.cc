// SPIR-V to WGSL in the web build, with Tint (Dawn's shader compiler, built with Emscripten: setup-tint.sh). WebGPU in a
// browser takes only WGSL, and the GPU backend makes its shaders as SPIR-V while it plays (usse_spirv.c), so each one is
// translated here as it's made.
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/tint/api/common/binding_point.h"
#include "src/tint/lang/core/ir/module.h"
#include "src/tint/lang/spirv/reader/reader.h"
#include "src/tint/lang/wgsl/writer/writer.h"

static char *dup(const std::string &s) {
	char *p = (char *)malloc(s.size() + 1);
	if (p) memcpy(p, s.c_str(), s.size() + 1);
	return p;
}

// the WGSL (malloc'd, the caller frees it), or 0 with *err (malloc'd too) saying why
extern "C" char *web_spirv_to_wgsl(const uint32_t *words, size_t nwords, char **err) {
	if (err) *err = 0;
	std::vector<uint32_t> in(words, words + nwords);
	tint::spirv::reader::Options ropt;
	// a combined image sampler becomes a texture (its own binding) and a sampler, which is moved WEB_SAMPLER_OFFSET up
	// so the next texture's binding stays free (sets 0 and 2: SDL_GPU's vertex and fragment samplers; wgpu_sdl.c)
	for (uint32_t g : {0u, 2u})
		for (uint32_t b = 0; b < 32; b++) ropt.sampler_mappings[tint::BindingPoint{g, b}] = tint::BindingPoint{g, b + 32};
	auto ir = tint::spirv::reader::ReadIR(in, ropt);
	if (ir != tint::Success) { if (err) *err = dup("spirv: " + ir.Failure().reason); return 0; }
	tint::wgsl::writer::Options wopt;
	auto out = tint::wgsl::writer::WgslFromIR(ir.Get(), wopt);
	if (out != tint::Success) { if (err) *err = dup("wgsl: " + out.Failure().reason); return 0; }
	return dup(out->wgsl);
}

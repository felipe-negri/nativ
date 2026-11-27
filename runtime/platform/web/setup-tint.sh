#!/bin/bash
# setup-tint.sh <dawn checkout> <out>: Tint's SPIR-V reader and WGSL writer built with Emscripten (emcc on the PATH), for the
# web build's shader translation (spv2wgsl.cc): <out>/link.txt names what the game links (RECOMP_WEB_TINT=<out>).
# The checkout needs third_party/{spirv-headers/src,spirv-tools/src,abseil-cpp} at the revisions its DEPS names, and its
# third_party/CMakeLists.txt let through SPIRV-Tools under Emscripten ("if (EMSCRIPTEN)" -> "if (EMSCRIPTEN AND NOT
# TINT_BUILD_SPV_READER)" before the "Force ENABLE_RTTI" block).
set -euo pipefail
D=$(cd "$1" && pwd); OUT=$(mkdir -p "$2" && cd "$2" && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
emcmake cmake -S "$D" -B "$D/out/web" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-pthread -DCMAKE_CXX_FLAGS=-pthread \
  -DDAWN_BUILD_SAMPLES=OFF -DDAWN_BUILD_TESTS=OFF -DTINT_BUILD_TESTS=OFF -DDAWN_ENABLE_VULKAN=OFF -DDAWN_ENABLE_OPENGLES=OFF \
  -DDAWN_ENABLE_DESKTOP_GL=OFF -DDAWN_ENABLE_NULL=OFF -DDAWN_USE_GLFW=OFF -DTINT_BUILD_SPV_READER=ON -DTINT_BUILD_WGSL_WRITER=ON \
  -DTINT_BUILD_SPV_WRITER=OFF -DTINT_BUILD_GLSL_WRITER=OFF -DTINT_BUILD_HLSL_WRITER=OFF -DTINT_BUILD_MSL_WRITER=OFF \
  -DTINT_BUILD_CMD_TOOLS=OFF -DTINT_BUILD_GLSL_VALIDATOR=OFF -DTINT_BUILD_IR_BINARY=OFF -DDAWN_FETCH_DEPENDENCIES=OFF
ninja -C "$D/out/web" SPIRV-Tools-opt tint_lang_spirv_reader tint_lang_wgsl_writer
DEF="-DNDEBUG -DDAWN_HAVE_UTILS_BUILD_CONFIG -DTINT_BUILD_GLSL_VALIDATOR=0 -DTINT_BUILD_GLSL_WRITER=0 -DTINT_BUILD_HLSL_WRITER=0 -DTINT_BUILD_IR_BINARY=0
 -DTINT_BUILD_IS_LINUX=1 -DTINT_BUILD_IS_MAC=0 -DTINT_BUILD_IS_WIN=0 -DTINT_BUILD_MSL_WRITER=0 -DTINT_BUILD_NULL_WRITER=0 -DTINT_BUILD_SPV_READER=1
 -DTINT_BUILD_SPV_WRITER=0 -DTINT_BUILD_WGSL_READER=1 -DTINT_BUILD_WGSL_WRITER=1 -DTINT_ENABLE_IR_DUMPING=1 -DTINT_ENABLE_IR_VALIDATION_ASSERTS=1"
em++ -O2 -pthread -std=c++20 -fno-exceptions -fno-rtti $DEF -I"$D" -I"$D/include" -c "$HERE/spv2wgsl.cc" -o "$OUT/spv2wgsl.o"
{ echo "$OUT/spv2wgsl.o"; echo "-Wl,--start-group"; find "$D/out/web" -name '*.a' | sort; echo "-Wl,--end-group"; } > "$OUT/link.txt"
echo "$OUT/link.txt"

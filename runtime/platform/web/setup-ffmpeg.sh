#!/bin/bash
# setup-ffmpeg.sh <ffmpeg-x.y.z.tar.xz> <prefix>: FFmpeg's H.264, AAC and MP3 decoders (the Linux toolchain's set) built with
# Emscripten (emcc on the PATH) into <prefix>, for RECOMP_WEB_FFMPEG=<prefix>. No assembly, no threads of its own.
# shortcut: --disable-pthreads (FFmpeg warns its libraries then aren't for threaded programs; each decoder here is used by one
# thread at a time); build it with threads if two movies at once ever misbehave
set -euo pipefail
SRC=$(mktemp -d); trap 'rm -rf "$SRC"' EXIT
tar xJf "$1" -C "$SRC" --strip-components 1; cd "$SRC"
emconfigure ./configure --prefix="$2" --cc=emcc --cxx=em++ --ar=emar --ranlib=emranlib --nm=emnm \
  --target-os=none --arch=x86_32 --enable-cross-compile --disable-asm --disable-inline-asm --disable-stripping \
  --extra-cflags="-pthread -O2" --extra-ldflags="-pthread" \
  --enable-static --disable-shared --disable-everything --disable-programs --disable-doc --disable-network --disable-autodetect \
  --disable-avdevice --disable-avformat --disable-swscale --disable-swresample --disable-avfilter --disable-debug --disable-pthreads \
  --enable-decoder=h264 --enable-decoder=aac --enable-decoder=mp3float --enable-parser=h264 --enable-parser=hevc
make -j"$(nproc)" && make install

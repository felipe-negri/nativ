# The web build (experimental)

A game's runtime and recompiled code built with Emscripten into WebAssembly, played in a browser. It runs the software
renderer (`gfx_soft.c`) for now: SDL's GPU API has no WebGPU backend, so the GPU path waits for one of our own.

## Build and play

```sh
source <emsdk>/emsdk_env.sh
TARGET=web RECOMP_BIN=web ./vitarecomp build <title>                  # recomp/game_web(.wasm)
python3 runtime/platform/web/make_page.py <title> <out>               # index.html, run.json, game/ (links)
node <out>/serve.mjs <out> 8790                                       # COOP/COEP + Range
```

`RECOMP_WEB_NODE=1` at build links for Node instead (`ldflags-node.txt`: NODERAWFS), so `RECOMP_BIN=web ./vitarecomp test
<title>` runs the headless test in Node.

## How it fits in 4 GiB

wasm32 has 4 GiB for everything. The guest arena is the 2.5 GiB from 0xF8000000 up through 0x98000000 read modulo 2^32
(`platform_posix.c` plat_reserve), and `G()` (`recompiler/rt.h`) adds as an integer so the address wraps. Guest
addresses 0x98000000-0xF7FFFFFF aren't backed.

## Files

`web.c` mounts the page's `game/` folder at `/web` with WasmFS's fetch backend (chunks over HTTP Range), from
`game/manifest.txt`. Saves are in memory. `window.c` sends each software frame to the page (`Module.webShow`) and takes
its touch and buttons (`web_touch`, `web_pad`).

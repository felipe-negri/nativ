#!/usr/bin/env python3
"""make_page.py <title> <out>: a page that plays a game's web build (vitarecomp build with TARGET=web RECOMP_BIN=web) in a
browser, written to <out>: index.html, the program (game_web.js/.wasm) and game/, the files it reads over HTTP -- the
game's fs/app0 and its memory images, linked, not copied -- with game/manifest.txt naming them (web.c). The run itself
(argv and environment) is vitarecomp test's, taken by running it under dumprun.py, with paths moved to /web. Serve <out>
with serve.mjs (COOP/COEP for threads, Range for the game's data).
  WEB_ENV="A=1 B=2": more settings for the run (RECOMP_TOUCH="" drops the test's scripted taps, which make_page does)"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
title, out = sys.argv[1], os.path.abspath(sys.argv[2])
tmp = tempfile.mktemp(suffix=".json")
env = dict(os.environ, RECOMP_BIN="web", RECOMP_RUNNER=os.path.join(HERE, "dumprun.py"), WEB_RUN_JSON=tmp)
env.pop("TARGET", None)
subprocess.run([os.path.join(ROOT, "vitarecomp"), "test", title], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
if not os.path.isfile(tmp): sys.exit("make_page: vitarecomp test didn't start the game (build it first)")
run = json.load(open(tmp)); os.remove(tmp)
cwd, argv = run["cwd"], run["argv"]
exe = os.path.realpath(argv[0]); recomp = os.path.dirname(exe)
game = os.path.join(out, "game"); os.makedirs(os.path.join(game, "recomp"), exist_ok=True); os.makedirs(os.path.join(game, "fs"), exist_ok=True)
files = []
def link(src, rel):   # src served as game/<rel>, listed in the manifest
    dst = os.path.join(game, rel)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.realpath(src), dst)
    if os.path.isdir(src):
        for d, _, fs in os.walk(src, followlinks=True):
            files.extend(os.path.join(rel, os.path.relpath(os.path.join(d, f), src)) for f in fs)
    else: files.append(rel)
def web_path(p):   # a path of the native run, as the page's program sees it
    a = os.path.realpath(os.path.join(cwd, p))
    if a.startswith(recomp + os.sep) and a.endswith(".img"):
        link(a, os.path.join("recomp", os.path.basename(a))); return "/web/recomp/" + os.path.basename(a)
    return p
argv = [web_path(a) for a in argv[1:]]
renv = run["env"]
renv.pop("RECOMP_RUNNER", None); renv.pop("RECOMP_SHOT", None); renv.pop("RECOMP_SHOT_LAST", None); renv.pop("RECOMP_GFX_COVERAGE", None)
renv["RECOMP_TOUCH"] = ""
for k in ("RECOMP_CLOCK", "RECOMP_GFX", "RECOMP_SHADERS", "RECOMP_INPUT"): renv.pop(k, None)   # (the test's fixed clock and renderer: the page picks the renderer, index.html)
if renv.get("RECOMP_MODULES"): renv["RECOMP_MODULES"] = ",".join(web_path(p) for p in renv["RECOMP_MODULES"].split(","))
renv.pop("RECOMP_MODULE_BASES", None)
link(os.path.join(cwd, renv.get("RECOMP_FS", "fs"), "app0"), os.path.join("fs", "app0"))
renv["RECOMP_FS"] = "/web/fs"; renv["RECOMP_WEB_BASE"] = "game/"; renv["RECOMP_WEB_SAVES"] = "/web/fs/savedata0"
for w in (os.environ.get("WEB_ENV") or "").split():
    k, _, v = w.partition("="); renv[k] = v
open(os.path.join(game, "manifest.txt"), "w").write("".join(f + "\n" for f in files))
for f in ("game_web.wasm",):
    d = os.path.join(out, f)
    if os.path.lexists(d): os.remove(d)
    os.symlink(os.path.join(recomp, f), d)
d = os.path.join(out, "game_web.js")
if os.path.lexists(d): os.remove(d)
os.symlink(exe, d)
json.dump({"argv": argv, "env": renv}, open(os.path.join(out, "run.json"), "w"), indent=1)
for f in ("index.html", "serve.mjs"):
    open(os.path.join(out, f), "w").write(open(os.path.join(HERE, f)).read())
print(f"{out}: {len(files)} files; node {os.path.join(out, 'serve.mjs')} {out}")

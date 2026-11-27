// the page's game (runtime/platform/web): its run.json (argv and environment, made by tools/web/make-page.py) as the
// program's, read before it starts; RECOMP_WEB_BASE is the folder of the game's files (web.c)
Module.preRun = (Module.preRun || []).concat(() => {
  const run = Module.webRun;
  if (!run) return;
  for (const k in run.env) ENV[k] = run.env[k];
});

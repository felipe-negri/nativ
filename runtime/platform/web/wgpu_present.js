// The web build's frames straight from the GPU (wgpu_sdl.c WSDL_web_present): the GPU thread draws each frame into an
// OffscreenCanvas of its own and hands the page an ImageBitmap of it (a transfer, no copy through memory), which the page
// puts on its canvas (index.html Module.webFrame). Messages from a pthread to the page go through emscripten's worker
// channel: cmd 9 (CMD_CALL_HANDLER, libpthread.js) calls Module[handler](...args) on the page.
addToLibrary({
  wsdl_canvas__deps: ['$specialHTMLTargets'],
  wsdl_canvas: (w, h) => {
    let c = specialHTMLTargets['#wgpu-frame'];
    if (!c) { c = new OffscreenCanvas(w, h); specialHTMLTargets['#wgpu-frame'] = c; }
    else if (c.width != w || c.height != h) { c.width = w; c.height = h; }
  },
  // after the queue has done the frame's work (taken right away, Chrome hands over an empty bitmap); a frame finished while the
  // last is still on its way is dropped (wsdl_frame_busy)
  wsdl_post_frame__deps: ['$specialHTMLTargets', '$WebGPU'],
  wsdl_post_frame: (devPtr) => {
    const c = specialHTMLTargets['#wgpu-frame'];
    if (!c) return;
    globalThis.__wsdlBusy = 1;
    WebGPU.getJsObject(devPtr).queue.onSubmittedWorkDone().then(() => {
      const bmp = c.transferToImageBitmap();
      globalThis.__wsdlBusy = 0;
      postMessage({ cmd: 9, handler: 'webFrame', args: [bmp] }, [bmp]);
    });
  },
  wsdl_frame_busy: () => globalThis.__wsdlBusy | 0,
});

/* The web build's file system (runtime/platform/web/README.md). With RECOMP_WEB_BASE set (the page's pre.js sets it to
 * the URL of the game's files), /web is that folder over HTTP: WasmFS's fetch backend reads each file in chunks as the
 * game asks for them (HTTP Range), so the 3 GB of a game's data never download whole. The page's manifest.txt names every
 * file (a path relative to the base per line); each is created here, since the fetch backend can't list a folder.
 * The saves (fs/savedata0) are in memory for now. Without RECOMP_WEB_BASE (the Node runner, NODERAWFS) nothing changes. */
#ifdef __EMSCRIPTEN__
#include <emscripten/wasmfs.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* weak: the Node runner links without WasmFS (NODERAWFS) and never calls these (no RECOMP_WEB_BASE there) */
__attribute__((weak)) backend_t wasmfs_create_fetch_backend(const char *base_url, uint32_t chunk_size);
__attribute__((weak)) backend_t wasmfs_create_memory_backend(void);
__attribute__((weak)) int wasmfs_create_directory(const char *path, mode_t mode, backend_t backend);

static void mkdirs(char *path) {   /* every folder above the file at path */
	for (char *p = path + 1; *p; p++)
		if (*p == '/') { *p = 0; mkdir(path, 0777); *p = '/'; }
}

void web_setup(void) {
	const char *base = getenv("RECOMP_WEB_BASE");
	if (!base) return;
	backend_t fetch = wasmfs_create_fetch_backend(base, 4u << 20);
	if (wasmfs_create_directory("/web", 0777, fetch)) { fprintf(stderr, "web: can't mount %s at /web\n", base); exit(1); }
	int fd = open("/web/manifest.txt", O_RDONLY | O_CREAT, 0666);
	FILE *m = fd >= 0 ? fdopen(fd, "r") : 0;
	if (!m) { fprintf(stderr, "web: no manifest at %smanifest.txt\n", base); exit(1); }
	char line[1024], path[1100]; int n = 0;
	while (fgets(line, sizeof line, m)) {
		line[strcspn(line, "\r\n")] = 0;
		if (!line[0]) continue;
		snprintf(path, sizeof path, "/web/%s", line);
		mkdirs(path);
		int f = open(path, O_RDONLY | O_CREAT, 0666);
		if (f < 0) fprintf(stderr, "web: %s: %s\n", path, strerror(errno)); else { close(f); n++; }
	}
	fclose(m);
	/* the saves: a folder of the memory backend inside the fetched tree (shortcut: lost on reload; a real store comes with the hub) */
	const char *saves = getenv("RECOMP_WEB_SAVES");
	if (saves) { mkdir(saves, 0777); rmdir(saves); wasmfs_create_directory(saves, 0777, wasmfs_create_memory_backend()); }
	fprintf(stderr, "web: %d files at %s\n", n, base);
}
#endif

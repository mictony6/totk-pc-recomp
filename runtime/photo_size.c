// Camera photo render size: the picture the camera draws the scene into follows TOTK_PHOTO_RES (photo_quality.c).
//
// Set photo_size (recomp/patches-v143.txt) puts a call to photo_render_size where gsys::CopyLayerTexture's picture is
// made when a scene loads (main+0xb71b2c, before main+0xb7479c with w1 x w2 and heap x4). The game's size is a fixed
// 1280x720; the photo was stretched from it, so a larger photo alone added no detail. w1 x w2 become the photo's size,
// and the host performs the instruction the bl replaced (mov x4, x22: the scene heap "CreateModelScene"), which holds
// the larger picture because resolution.c grows its parent heap for photo_res.
#include <stdint.h>

#include "host.h"

#if __has_include("patches.h")
#include "patches.h"
#endif

#ifdef RT_PATCH_PAGE
#define HOST_PHOTO_RENDER_SIZE (RT_PATCH_PAGE + 0xf10)
#define HOST_PHOTO_RESOURCE_SIZE_X20 (RT_PATCH_PAGE + 0xf40)
#define HOST_PHOTO_RESOURCE_SIZE_X19 (RT_PATCH_PAGE + 0xf30)
#define HOST_PHOTO_RESOURCE_SIZE_X26 (RT_PATCH_PAGE + 0xf20)

static void photo_render_size(Cpu *c) {
    uint32_t w, h;
    photo_size(&w, &h);
    c->x[1] = w;
    c->x[2] = h;
    c->x[4] = c->x[22];
    photo_page_init();   // the icon square (page +136), written again before any photo
}

// The heap size main+0x15e1f0 gave the resource unit `unit` (x0), raised for a stored photo to what its decode needs;
// then the load the bl replaced: w8 = [unit + 8].
static void resource_size(Cpu *c, uint64_t unit) {
    const char *path = (const char *)(uintptr_t)*(uint64_t *)(uintptr_t)(unit + 0x2d8);
    uint64_t need = c->x[0] && mem_guest_readable((uint64_t)(uintptr_t)path, 1) ? photo_heap_need(path) : 0;
    if (need > (uint32_t)c->x[0]) c->x[0] = need;
    c->x[8] = *(const uint32_t *)(uintptr_t)(unit + 8);
}
static void photo_resource_size_x20(Cpu *c) { resource_size(c, c->x[20]); }   // main+0x2899450
static void photo_resource_size_x19(Cpu *c) { resource_size(c, c->x[19]); }   // main+0x2891d8c, 0x5459bc, 0xdaae90
static void photo_resource_size_x26(Cpu *c) { resource_size(c, c->x[26]); }   // main+0x15586c, 0x155b70

__attribute__((constructor)) static void photo_size_register(void) {
    if (rt_game_version != 143) return;
    rt_register_host(HOST_PHOTO_RENDER_SIZE, photo_render_size);
    rt_register_host(HOST_PHOTO_RESOURCE_SIZE_X20, photo_resource_size_x20);
    rt_register_host(HOST_PHOTO_RESOURCE_SIZE_X19, photo_resource_size_x19);
    rt_register_host(HOST_PHOTO_RESOURCE_SIZE_X26, photo_resource_size_x26);
}
#endif

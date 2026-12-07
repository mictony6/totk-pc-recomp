// Camera photo quality: TOTK_PHOTO_HQ (default 1, read at start) raises the file size the game allows a Purah Pad
// camera photo from 64 KiB to 512 KiB.
//
// ui::SerializeCapture (main+0x207bee0 on 1.4.3) encodes the 1280x720 capture with nn::image::JpegEncoder (4:2:0) and
// searches the quality from 1 to 100 for the highest whose file fits the DataSizeLimit of the capture's entry in
// UI/ScreenCaptureSetting/ScreenCaptureSettingTable.game__ui__ScreenCaptureSettingTable.bgyml (Pack/Bootup.Nin_NX_NVN.
// pack.zs). The SheikahCameraPhotograph entry, the camera's photos and the Hyrule Compendium's, allows 65536 bytes,
// so a photo lands at quality 40 to 90 depending on the scene: blocks around edges, grass and fur. The function at
// main+0x3f19f4 sizes a buffer from the same value, so the value itself is raised rather than the compare in the
// search. romfs.c serves the Bootup pack with that one value changed (pack_edit.c), over a mod's Bootup pack when one
// replaces it.
//
// 512 KiB keeps a 2560x1440 photo (photo_res 1440, full colour) at about JPEG quality 90 to 95, 250 to 500 KB; at
// 1 MiB the search reached quality 100 and 400 to 900 KB a photo, the same to the eye at twice the size.
// 1 MiB is what the "Purah Pad - HQ Photography" mod (MyraZaWitch, after ChucksFeedAndSeed) sets and tested on 1.4.3,
// also on this port: photos come out at about 95 % quality, 250 to 300 KB, and the album and the Compendium show them.
// Its notes say a capture above 1280x720 or a limit above 2 MiB breaks the camera's viewfinder after a shot, so the
// size of the photo stays by default. TOTK_PHOTO_RES (720, 900, 1080 or 1440; default 720, the game's) sets the
// entry's Size to that height at 16:9 (photo_size.c makes the camera draw at that size), and the album thumbnails and
// Compendium icons grow with it (edit_photo).
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#define MEMBER "UI/ScreenCaptureSetting/ScreenCaptureSettingTable.game__ui__ScreenCaptureSettingTable.bgyml"
#define TARGET "SheikahCameraPhotograph"
#define LIMIT (512u << 10)

int photo_hq_wanted(void) { return cfg_bool("TOTK_PHOTO_HQ"); }

typedef struct {
    const uint8_t *p;
    size_t n;
    uint32_t keys, nkeys, strs, nstrs;
} Byml;

// The name of key `k` of the key table, NULL when it is out of the file.
static const char *table_string(const Byml *b, uint32_t table, uint32_t count, uint32_t k) {
    uint32_t at;
    if (k >= count || !pack_u32(b->p, b->n, table + 4 + 4 * (size_t)k, &at) || (size_t)table + at >= b->n ||
        !memchr(b->p + table + at, 0, b->n - table - at))
        return NULL;
    return (const char *)b->p + table + at;
}

// Entry `key` of the dictionary node at `dict`: its type and the offset of its 32-bit value; 0 when it is not there.
static int dict_get(const Byml *b, uint32_t dict, const char *key, uint32_t *type, size_t *val) {
    uint32_t head, e;
    if (!pack_u32(b->p, b->n, dict, &head) || (head & 0xff) != 0xc1) return 0;
    for (uint32_t i = 0; i < head >> 8; i++) {
        if (!pack_u32(b->p, b->n, dict + 4 + 8 * (size_t)i, &e)) return 0;
        const char *name = table_string(b, b->keys, b->nkeys, e & 0xffffff);
        if (!name || strcmp(name, key)) continue;
        *type = e >> 24;
        *val = dict + 8 + 8 * (size_t)i;
        return 1;
    }
    return 0;
}

typedef struct { uint32_t was, w, h, was_w, was_h; int changed; } Edit;

// The int value of entry `key` of dictionary `dict` (*at its offset); 0 when it is not there or not an int.
static int dict_int(const Byml *b, uint32_t dict, const char *key, size_t *at, uint32_t *v) {
    uint32_t type;
    return dict_get(b, dict, key, &type, at) && (type == 0xd1 || type == 0xd3) && pack_u32(b->p, b->n, *at, v);
}

// A side of a thumbnail or icon for a photo `h` high: it grows by half as much as the photo (1.5x at 1440), rounded to
// a multiple of 8 like the game's own sizes (168, 256x144). A side that is not (an icon of 210 at photo_res 1080) made
// the game write the decoded picture past the end of its texture, and the game stopped.
static uint32_t small_side(uint32_t side, uint32_t h) { return (side * (720 + (h - 720) / 2) / 720 + 4) & ~7u; }

// Entry `entry`'s DataSizeLimit and Size: their offsets and values; 0 when one is missing.
static int entry_size(const Byml *b, uint32_t entry, size_t *lat, uint32_t *limit, size_t *xat, uint32_t *x, size_t *yat,
                      uint32_t *y) {
    uint32_t type, size;
    return dict_int(b, entry, "DataSizeLimit", lat, limit) && dict_get(b, entry, "Size", &type, xat) && type == 0xc1 &&
           pack_u32(b->p, b->n, *xat, &size) && dict_int(b, size, "X", xat, x) && dict_int(b, size, "Y", yat, y);
}

// In the SettingTable entry whose Target is SheikahCameraPhotograph: DataSizeLimit raised to LIMIT when it is lower
// (photo_hq), Size set to e->w x e->h when they are not 0 (photo_res). With photo_res the album thumbnails
// (SheikahCameraThumbnail) and the Hyrule Compendium icons (PictureBookIcon) grow by half as much as the photo (1.5x
// at 1440), and their size limits by that factor squared: sharper in the album and the Compendium, which may hold
// many icons in memory at once, so not as much as the photo.
// e->changed says whether a byte moved.
static int edit_photo(uint8_t *p, size_t n, void *ctx) {
    Edit *e = ctx;
    uint32_t root, head, type, arr;
    size_t val;
    int found = 0;
    Byml b = {.p = p, .n = n};
    if (n < 16 || memcmp(p, "YB", 2) || !pack_u32(p, n, 4, &b.keys) || !pack_u32(p, n, 8, &b.strs) ||
        !pack_u32(p, n, 12, &root) || !pack_u32(p, n, b.keys, &head) || (head & 0xff) != 0xc2)
        goto none;
    b.nkeys = head >> 8;
    if (!pack_u32(p, n, b.strs, &head) || (head & 0xff) != 0xc2) goto none;
    b.nstrs = head >> 8;
    if (!dict_get(&b, root, "SettingTable", &type, &val) || type != 0xc0 || !pack_u32(p, n, val, &arr) ||
        !pack_u32(p, n, arr, &head) || (head & 0xff) != 0xc0)
        goto none;
    uint32_t count = head >> 8;
    size_t items = arr + 4 + ((count + 3) & ~(size_t)3);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t entry, s, v, x, y;
        size_t lat, xat, yat;
        if (arr + 4 + i >= n || p[arr + 4 + i] != 0xc1 || !pack_u32(p, n, items + 4 * (size_t)i, &entry)) continue;
        if (!dict_get(&b, entry, "Target", &type, &val) || type != 0xa0 || !pack_u32(p, n, val, &s)) continue;
        const char *target = table_string(&b, b.strs, b.nstrs, s);
        if (!target) continue;
        if (!strcmp(target, TARGET)) {
            if (!entry_size(&b, entry, &lat, &v, &xat, &e->was_w, &yat, &e->was_h)) goto none;
            found = 1;
            e->was = v;
            if (photo_hq_wanted() && v < LIMIT) {
                v = LIMIT;
                memcpy(p + lat, &v, 4);
                e->changed = 1;
            }
            if (e->w && (e->w != e->was_w || e->h != e->was_h)) {
                memcpy(p + xat, &e->w, 4);
                memcpy(p + yat, &e->h, 4);
                e->changed = 1;
            }
        } else if (e->h && (!strcmp(target, "SheikahCameraThumbnail") || !strcmp(target, "PictureBookIcon")) &&
                   entry_size(&b, entry, &lat, &v, &xat, &x, &yat, &y)) {
            uint32_t x2 = small_side(x, e->h), y2 = small_side(y, e->h);
            uint64_t v2 = (uint64_t)v * x2 * y2 / ((uint64_t)x * y);
            if (v2 > LIMIT) v2 = LIMIT;
            rt_log("photo quality: %s Size %ux%u -> %ux%u, DataSizeLimit %u -> %u bytes", target, x, y, x2, y2, v,
                   (uint32_t)v2);
            memcpy(p + xat, &x2, 4);
            memcpy(p + yat, &y2, 4);
            v = (uint32_t)v2;
            memcpy(p + lat, &v, 4);
            e->changed = 1;
        }
    }
    if (!found) goto none;
    if (!e->changed) rt_log("photo quality: the %s entry already has what the settings ask for", TARGET);
    return e->changed;
none:
    rt_log("photo quality: no %s DataSizeLimit and Size in %s; the photos keep the game's", TARGET, MEMBER);
    return 0;
}

// The photo height photo_res asks for (720, the game's, is 0: no change).
static uint32_t photo_height(void) {
    double h = cfg_double("TOTK_PHOTO_RES");
    return h == 900 || h == 1080 || h == 1440 ? (uint32_t)h : 0;
}

int photo_overlay_wanted(void) { return photo_hq_wanted() || photo_height(); }

void photo_size(uint32_t *w, uint32_t *h) {
    uint32_t ph = photo_height();
    *h = ph ? ph : 720;
    *w = *h * 16 / 9;
}

// The Hyrule Compendium icon's square and centre at patch page +136, +140, +144 (set photo_size in
// recomp/patches-v143.txt): 422.0, -640.0 and -360.0 times the photo's width / 1280, the game's values at 720.
void photo_page_init(void) {
    uint8_t *page = rt_patch_page();
    uint32_t w, h;
    if (!page) return;
    photo_size(&w, &h);
    float k = (float)w / 1280.0f, f[3] = {422.0f * k, -640.0f * k, -360.0f * k};
    memcpy(page + 136, f, sizeof f);
}

// ---- stored photos larger than photo_res
// The game decodes the album's and the Compendium's photos at their own size, into textures and heaps it sizes from
// the table's Size. After photos at 1440, a start at 1080 had too little room for an old one: saving a Compendium
// photo loaded the entry's old 2560x1440 one, its texture got no storage and the game stopped (nvn: texture handle ids
// out of range). So the save's working copy, made at the game's first save access (fs_host.c work_create), has every
// photo larger than what photo_res makes now scaled down to that size; the game's next commit keeps them, and the
// earlier saves in save-backup keep the originals.

// The width and height in the JPEG header (SOF0 to SOF2) of the file at path; 0 when there is none in its first 64 KiB.
static int jpeg_size(const char *path, uint32_t *w, uint32_t *h) {
    static uint8_t buf[65536];
    PlatFile *f = plat_fs_open(path, 0, NULL);
    if (!f) return 0;
    int64_t n = plat_file_pread(f, buf, sizeof buf, 0);
    plat_file_close(f);
    for (int64_t i = 2; i + 9 < n;) {
        if (buf[i] != 0xff) return 0;
        uint8_t m = buf[i + 1];
        if (m >= 0xc0 && m <= 0xc2) {
            *h = (uint32_t)buf[i + 5] << 8 | buf[i + 6];
            *w = (uint32_t)buf[i + 7] << 8 | buf[i + 8];
            return 1;
        }
        i += 2 + ((int64_t)buf[i + 2] << 8 | buf[i + 3]);
    }
    return 0;
}

static int ends_with(const char *s, const char *tail) {
    size_t n = strlen(s), t = strlen(tail);
    return n >= t && !strcmp(s + n - t, tail);
}

// The size and the byte limit the game gives a stored photo named `name` now (edit_photo's values; the game's own at
// 720): camera and Compendium photos, album thumbnails, Compendium icons. 0 for any other file.
static int photo_target(const char *name, uint32_t *w, uint32_t *h, uint32_t *limit) {
    uint32_t ph = photo_height() ? photo_height() : 720, sw, sh, base;
    if (ends_with(name, "_Photo.jpg") || ends_with(name, "_Detail.jpg")) {
        photo_size(w, h);
        *limit = photo_hq_wanted() ? LIMIT : 65536;
        return 1;
    }
    if (ends_with(name, "_Thumb.jpg")) sw = 256, sh = 144, base = 10240;
    else if (ends_with(name, "_Icon.jpg")) sw = sh = 168, base = 7938;
    else return 0;
    *w = small_side(sw, ph);
    *h = small_side(sh, ph);
    uint64_t v = (uint64_t)base * *w * *h / ((uint64_t)sw * sh);
    *limit = (uint32_t)(v > LIMIT ? LIMIT : v);
    return 1;
}

// The heap a stored photo at `path` (album/..., picturebook/... as the game names the resource) needs to be decoded at
// the size photo_res gives it: the decoder's copy and the texture, 4 bytes a pixel each, the file at its size limit,
// and 64 KiB; 0 for any other file.
uint64_t photo_heap_need(const char *path) {
    uint32_t w, h, limit;
    if (strncmp(path, "album/", 6) && strncmp(path, "picturebook/", 12)) return 0;
    const char *name = strrchr(path, '/') + 1;
    if (!photo_target(name, &w, &h, &limit)) return 0;
    return (uint64_t)w * h * 8 + limit + (64u << 10);
}

#ifndef _WIN32
int photo_shrink(const char *path, uint32_t w, uint32_t h, uint32_t limit) {   // photo_shrink_win.cpp on Windows
    (void)path, (void)w, (void)h, (void)limit;
    return 0;
}
#endif

typedef struct { char dir[PLAT_PATH_MAX]; int shrunk, failed; } Shrink;

static int shrink_one(const char *name, int kind, uint64_t size, void *ctx) {
    Shrink *s = ctx;
    uint32_t w, h, tw, th, limit;
    char path[PLAT_PATH_MAX];
    (void)size;
    if (kind == PLAT_FS_DIR || !photo_target(name, &tw, &th, &limit) ||
        snprintf(path, sizeof path, "%s/%s", s->dir, name) >= (int)sizeof path || !jpeg_size(path, &w, &h) ||
        (w <= tw && h <= th))
        return 1;
    if (photo_shrink(path, tw, th, limit)) s->shrunk++;
    else {
        s->failed++;
        rt_log("photo quality: cannot shrink %s (%ux%u) to %ux%u", path, w, h, tw, th);
    }
    return 1;
}

void photo_shrink_saves(const char *save) {
    static const char *const sub[] = {"album", "picturebook"};
    Shrink s = {.shrunk = 0};
    uint64_t t0 = plat_now_ns();
    for (int i = 0; i < 2; i++) {
        if (snprintf(s.dir, sizeof s.dir, "%s/%s", save, sub[i]) >= (int)sizeof s.dir || !plat_dir_exists(s.dir))
            continue;
        plat_fs_list(s.dir, shrink_one, &s);
    }
    if (s.shrunk || s.failed)
        rt_log("photo quality: %d stored photos larger than photo_res now makes scaled down to it (%d failed), %.0f ms",
               s.shrunk, s.failed, (plat_now_ns() - t0) / 1e6);
}

// Room the UI heaps need for a photo larger than 1280x720: the capture is read back (4 bytes a pixel) and encoded
// (2 bytes a pixel of output buffer) in a heap the photo serializer carves for itself, and the camera's preview and the
// album hold the picture as textures. At photo_res 1080 without more room the camera froze after a shot with a black
// viewfinder. The camera's own picture of the scene (set photo_size) comes from a scene heap that takes what is left
// of "ゲームグラフィックス". 16 bytes per extra pixel, whole MiB, for each of "GameUI", "UI" and that heap
// (resolution.c res_heapdef_build); memory.c grows the application pool by all three.
static uint64_t extra_kib_for(uint64_t h) {
    if (h <= 720) return 0;
    uint64_t w = h * 16 / 9, bytes = (w * h - 1280u * 720u) * 16;
    return ((bytes + (1u << 20) - 1) >> 20) << 10;
}

// The room for a 2560x1440 photo at any photo_res above 720: at 1080 with room for 1080 alone (18 MiB a heap) the game
// stopped when it showed a new photo's thumbnail after a shot (its texture got no storage, nvn: texture handle ids out
// of range), where the 1440 room (44 MiB a heap) held.
uint64_t photo_heap_extra_kib(void) { return photo_height() ? extra_kib_for(1440) : 0; }

// A picture the game puts on a model, such as the frame in Link's house gallery (main+0x1b8a30c), is decoded in a heap
// "JpgInitWork" of 1.2 x 4 bytes per pixel of the photo setting's Size, carved from "agl::WorkHeap" (HeapDef "AglWork",
// 5 MiB: 1280x720 needs 4.4 MB). At photo_res 900 it was refused every frame and the frame stayed an empty dark panel.
// resolution.c res_heapdef_build grows AglWork and its parent "Graphics" by the difference to 2560x1440 (whole MiB) at
// any photo_res above 720, as the heaps above.
uint64_t photo_work_extra_bytes(void) {
    if (!photo_height()) return 0;
    uint64_t bytes = (2560u * 1440u - 1280u * 720u) * 24 / 5;
    return ((bytes + (1u << 20) - 1) >> 20) << 20;
}

// memory.c grows the application pool by this: the three heaps of photo_heap_extra_kib and agl::WorkHeap.
uint64_t photo_pool_extra_kib(void) { return photo_heap_extra_kib() * 3 + (photo_work_extra_bytes() >> 10); }

int photo_pack_build(const void *in, size_t n, const void *zsdic, size_t zsdic_n, void **out, size_t *out_n) {
    Edit e = {.h = photo_height()};
    e.w = e.h * 16 / 9;
    *out = NULL;
    if (!photo_overlay_wanted() ||
        !pack_edit(in, n, "Pack/Bootup.Nin_NX_NVN.pack.zs", zsdic, zsdic_n, MEMBER, edit_photo, &e, "photo quality",
                   "the photos keep the game's size and size limit", out, out_n))
        return 0;
    rt_log("photo quality: %s DataSizeLimit %u -> %u bytes, Size %ux%u -> %ux%u", TARGET, e.was,
           photo_hq_wanted() && e.was < LIMIT ? LIMIT : e.was, e.was_w, e.was_h, e.w ? e.w : e.was_w,
           e.h ? e.h : e.was_h);
    return 1;
}

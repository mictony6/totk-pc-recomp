// Camera photo quality: TOTK_PHOTO_HQ (default 1, read at start) raises the file size the game allows a Purah Pad
// camera photo from 64 KiB to 1 MiB.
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
// 1 MiB is what the "Purah Pad - HQ Photography" mod (MyraZaWitch, after ChucksFeedAndSeed) sets and tested on 1.4.3,
// also on this port: photos come out at about 95 % quality, 250 to 300 KB, and the album and the Compendium show them.
// Its notes say a capture above 1280x720 or a limit above 2 MiB breaks the camera's viewfinder after a shot, so the
// size of the photo stays. The thumbnails (SheikahCameraThumbnail, 10 KiB) are left as they are.
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"

#define MEMBER "UI/ScreenCaptureSetting/ScreenCaptureSettingTable.game__ui__ScreenCaptureSettingTable.bgyml"
#define TARGET "SheikahCameraPhotograph"
#define LIMIT (1u << 20)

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

// Sets the DataSizeLimit of the SettingTable entry whose Target is SheikahCameraPhotograph to LIMIT when it is lower;
// *was gets the old value.
static int raise_limit(uint8_t *p, size_t n, void *ctx) {
    uint32_t *was = ctx, root, head, type, arr, v;
    size_t val;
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
        uint32_t entry, s;
        if (arr + 4 + i >= n || p[arr + 4 + i] != 0xc1 || !pack_u32(p, n, items + 4 * (size_t)i, &entry)) continue;
        if (!dict_get(&b, entry, "Target", &type, &val) || type != 0xa0 || !pack_u32(p, n, val, &s)) continue;
        const char *target = table_string(&b, b.strs, b.nstrs, s);
        if (!target || strcmp(target, TARGET)) continue;
        if (!dict_get(&b, entry, "DataSizeLimit", &type, &val) || (type != 0xd1 && type != 0xd3) ||
            !pack_u32(p, n, val, &v))
            goto none;
        *was = v;
        if (v >= LIMIT) {
            rt_log("photo quality: the %s limit is already %u bytes; the photos keep it", TARGET, v);
            return 0;
        }
        v = LIMIT;
        memcpy(p + val, &v, 4);
        return 1;
    }
none:
    rt_log("photo quality: no %s DataSizeLimit in %s; the photos keep the game's size limit", TARGET, MEMBER);
    return 0;
}

int photo_pack_build(const void *in, size_t n, const void *zsdic, size_t zsdic_n, void **out, size_t *out_n) {
    uint32_t was = 0;
    *out = NULL;
    if (!photo_hq_wanted() ||
        !pack_edit(in, n, "Pack/Bootup.Nin_NX_NVN.pack.zs", zsdic, zsdic_n, MEMBER, raise_limit, &was, "photo quality",
                   "the photos keep the game's size limit", out, out_n))
        return 0;
    rt_log("photo quality: %s DataSizeLimit %u -> %u bytes", TARGET, was, LIMIT);
    return 1;
}

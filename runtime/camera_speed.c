// Camera speed: TOTK_STICK_SENS (0.1 to 3, default 1, read at start) multiplies the game's own right-stick camera speeds.
// The game's Options menu offers five camera sensitivities, Very Low to Very High; their turn rates are the array
// StickSensitivity {0.8, 1.2, 1.6, 2.0, 2.4} in Component/PlayerCameraParam/PlayerCamera.game__component__
// PlayerCameraParam.bgyml inside Pack/Actor/PlayerCamera.pack.zs. romfs.c serves a copy of that pack with every entry
// multiplied (cam_pack_build), so the setting raises the camera's top speed as well as its speed at a partial tilt, at
// any of the five sensitivities. The mouse camera reaches the game as a right-stick deflection (input.c, mouse_camera),
// which divides it by the same factor (cam_speed_applied), so TOTK_MOUSE_SENS alone sets the mouse's speed.
//
// pack_edit.c unpacks and repacks the pack. A float in a BYML array is stored in the array itself, so the multiplied
// values take the bytes of the old ones and no offset moves.
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"

#define MEMBER "Component/PlayerCameraParam/PlayerCamera.game__component__PlayerCameraParam.bgyml"

static float applied = 1.0f;

float cam_speed_wanted(void) {
    double v = cfg_double("TOTK_STICK_SENS");
    return (float)(v < 0.1 ? 0.1 : v > 3 ? 3 : v);
}

float cam_speed_applied(void) { return applied; }

typedef struct { float k, was[8]; int count; } Scale;

// The StickSensitivity floats of the BYML p[0..n), multiplied by s->k; s->count is their number, 0 when the file has
// no such array.
static int scale_sensitivity(uint8_t *p, size_t n, void *ctx) {
    Scale *s = ctx;
    uint32_t keys, root, head;
    s->count = 0;
    if (n < 16 || memcmp(p, "YB", 2) || !pack_u32(p, n, 4, &keys) || !pack_u32(p, n, 12, &root) ||
        !pack_u32(p, n, root, &head) || (head & 0xff) != 0xc1 || !pack_u32(p, n, keys, &head) || (head & 0xff) != 0xc2)
        goto none;
    uint32_t nkeys = head >> 8;
    if (!pack_u32(p, n, root, &head)) goto none;
    for (uint32_t i = 0; i < head >> 8; i++) {
        uint32_t e, at, arr, ah;
        if (!pack_u32(p, n, root + 4 + 8 * (size_t)i, &e) || (e & 0xffffff) >= nkeys ||
            !pack_u32(p, n, keys + 4 + 4 * (size_t)(e & 0xffffff), &at))
            goto none;
        const char *name = (const char *)p + keys + at;
        if (keys + at + sizeof "StickSensitivity" > n || strcmp(name, "StickSensitivity")) continue;
        if (e >> 24 != 0xc0 || !pack_u32(p, n, root + 8 + 8 * (size_t)i, &arr) || !pack_u32(p, n, arr, &ah) ||
            (ah & 0xff) != 0xc0)
            goto none;
        uint32_t count = ah >> 8;
        size_t vals = arr + 4 + ((count + 3) & ~3u);
        if (!count || count > 8 || vals + 4 * (size_t)count > n) goto none;
        for (uint32_t j = 0; j < count; j++)
            if (p[arr + 4 + j] != 0xd2) goto none;
        for (uint32_t j = 0; j < count; j++) {
            float v;
            memcpy(&v, p + vals + 4 * j, 4);
            s->was[j] = v;
            v *= s->k;
            memcpy(p + vals + 4 * j, &v, 4);
        }
        s->count = (int)count;
        return 1;
    }
none:
    rt_log("camera speed: no StickSensitivity array in %s; the camera keeps its own speed", MEMBER);
    return 0;
}

int cam_pack_build(const void *in, size_t n, const void *zsdic, size_t zsdic_n, void **out, size_t *out_n) {
    Scale s = {.k = cam_speed_wanted()};
    *out = NULL;
    if (s.k == 1.0f) return 0;
    if (!pack_edit(in, n, "Pack/Actor/PlayerCamera.pack.zs", zsdic, zsdic_n, MEMBER, scale_sensitivity, &s,
                   "camera speed", "the camera keeps its own speed", out, out_n))
        return 0;
    float k = s.k, *was = s.was;
    int count = s.count;
    rt_log("camera speed: x%.2f, StickSensitivity %.2f %.2f %.2f %.2f %.2f -> %.2f %.2f %.2f %.2f %.2f", k, was[0],
           count > 1 ? was[1] : 0, count > 2 ? was[2] : 0, count > 3 ? was[3] : 0, count > 4 ? was[4] : 0, was[0] * k,
           count > 1 ? was[1] * k : 0, count > 2 ? was[2] * k : 0, count > 3 ? was[3] * k : 0,
           count > 4 ? was[4] * k : 0);
    return 1;
}

void cam_pack_served(void) { applied = cam_speed_wanted(); }

#version 460 core
in vec2 vUV;
out vec4 fragColor;

uniform vec2 uRes;
uniform int uMode;    // 1 shape, 2 erosion, 3 weather, 4 cloud type, 5 composed density
uniform float uSlice;   // 0..1: z slice for 3D noise, or height fraction for mode 5

#include "cloud_common.glsl"

const float DEBUG_EXTENT = 40000.0;   // metres shown (vertically) in mode 5

void main() {
    // Square preview anchored bottom-left, 1.0 tall.
    vec2 q = vec2(vUV.x * uRes.x / uRes.y, vUV.y);

    vec3 col = vec3(0.0);

    if (uMode == 1) {
        // q * 2: the square shows 2x2 tiles, so any seam in the tiling would be visible.
        col = vec3(texture(uShapeNoiseTex, vec3(q * 2.0, uSlice)).r);
    } else if (uMode == 2) {
        col = vec3(texture(uErosionNoiseTex, vec3(q * 2.0, uSlice)).r);
    } else if (uMode == 3) {
        vec2 w = texture(uWeatherTex, q * 2.0).rg;
        col = vec3(w.r, w.g * w.r, 0.0);              // red = density, green = type (where there is cloud)
    } else if (uMode == 4) {
        if (q.x <= 1.0) {
            vec2 p = texture(uCloudTypeTex, q).rg;    // x = type, y = height in layer
            col = vec3(p.r, p.g * p.r, 0.0);
        }
    } else if (uMode == 5) {
        vec3 pos = vec3(q.x * DEBUG_EXTENT, mix(CLOUD_BASE, CLOUD_TOP, uSlice), q.y * DEBUG_EXTENT);
        float d = cloudDensity(pos, true);
        float base = cloudDensity(pos, false);
        // white = final density; blue tint where erosion removed material
        col = vec3(d) + vec3(0.0, 0.0, max(base - d, 0.0));
    }

    fragColor = vec4(col, 1.0);
}
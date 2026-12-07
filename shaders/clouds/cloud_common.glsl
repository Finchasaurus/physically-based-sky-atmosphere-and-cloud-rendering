// Cloud density evaluation shared by the debug viewer and (next stage) the ray marcher.
// Included, so no #version here.
//
// World convention for this file: pos.xz = horizontal metres, pos.y = height above the ground.
// When ray marching on a planet, convert with  pos.y = length(p) - R_EARTH.

layout (binding = 0) uniform sampler2D uWeatherTex;      // rg: density, type
layout (binding = 1) uniform sampler2D uCloudTypeTex;    // rg: height profile, erosion
layout (binding = 2) uniform sampler3D uShapeNoiseTex;   // r : base shape
layout (binding = 3) uniform sampler3D uErosionNoiseTex; // r : erosion

const float CLOUD_BASE = 1500.0;    // m above ground
const float CLOUD_TOP = 4000.0;

const float WEATHER_TILE = 40000.0;   // world metres covered by one weather texture
const float SHAPE_TILE = 12000.0;   // one shape-noise tile (finest Worley cell ~ 375 m)
const float EROSION_TILE = 1200.0;    // one erosion tile (finest Worley cell ~ 75 m)

const float EROSION_STRENGTH = 0.4;

float remap(float v, float a, float b, float c, float d) {
    return c + (v - a) / max(b - a, 1e-4) * (d - c);
}

// Normalised density in 0..1 (the ray marcher multiplies by an extinction scale).
// withErosion = false gives the cheap base shape only.
float cloudDensity(vec3 pos, bool withErosion) {
    float hN = (pos.y - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);
    if (hN <= 0.0 || hN >= 1.0) return 0.0;

    // 1. Where are clouds, and what kind?
    vec2 weather = textureLod(uWeatherTex, pos.xz / WEATHER_TILE, 0.0).rg;

    // 2. What does that type look like at this height?
    vec2 profile = textureLod(uCloudTypeTex, vec2(weather.g, hN), 0.0).rg;

    float coverage = weather.r * profile.r;
    if (coverage <= 0.001) return 0.0;

    // 3. Carve the base shape: the more coverage, the lower the threshold the noise must beat.
    float shape = textureLod(uShapeNoiseTex, pos / SHAPE_TILE, 0.0).r;
    float d = clamp(remap(shape, 1.0 - coverage, 1.0, 0.0, 1.0), 0.0, 1.0) * coverage;

    // 4. Erode the edges with high-frequency noise, by the type's erosion amount.
    if (withErosion && d > 0.0) {
        float er = textureLod(uErosionNoiseTex, pos / EROSION_TILE, 0.0).r;
        float lo = er * profile.g * EROSION_STRENGTH;
        d = clamp(remap(d, lo, 1.0, 0.0, 1.0), 0.0, 1.0);
    }

    return d;
}
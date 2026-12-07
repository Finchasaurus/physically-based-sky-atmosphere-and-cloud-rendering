// Tileable noise library for the cloud textures (included, so no #version here).
// All functions take p in [0,1)^3 and an integer `period` = number of lattice cells per tile.
// Cell indices wrap modulo `period`, so the result repeats seamlessly every 1.0 in p.
//
// This is a GLSL port of the numpy prototype used to pick the constants below
// (value ranges, contrast), so change them together.

// Raw 3D Perlin with random gradients only reaches about +-0.5. Doubling it makes the
// fbm span roughly 0.23..0.76 instead of 0.37..0.63.
const float PERLIN_GAIN = 2.0;

// PCG 3D integer hash (Jarzynski & Olano, "Hash Functions for GPU Rendering").
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}

// Random vec3 in [0,1) for a lattice cell. The wrap here is what makes everything tile.
vec3 hash3(ivec3 cell, int period, uint seed) {
    ivec3 c = ((cell % period) + period) % period;   // % on negatives is implementation-defined
    uvec3 h = pcg3d(uvec3(c) + uvec3(seed, seed * 7u + 13u, seed * 31u + 101u));
    return vec3(h) * (1.0 / 4294967295.0);
}

// Distance to the nearest feature point (one random point per cell), ~0..1.
float worley(vec3 p, int period, uint seed) {
    vec3 x = p * float(period);
    ivec3 cell = ivec3(floor(x));
    vec3 f = x - vec3(cell);
    float d2 = 8.0;
    for (int k = -1; k <= 1; ++k)
    for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
        ivec3 o = ivec3(i, j, k);
        vec3 diff = vec3(o) + hash3(cell + o, period, seed) - f;
        d2 = min(d2, dot(diff, diff));
    }
    return sqrt(d2);
}

// 1 - Worley: bright round bumps ("cauliflower"), which is what the paper wants for clouds.
float worleyInv(vec3 p, int period, uint seed) {
    return 1.0 - clamp(worley(p, period, seed), 0.0, 1.0);
}

// Gradient noise, raw range ~ [-0.5, 0.5].
float perlin(vec3 p, int period, uint seed) {
    vec3 x = p * float(period);
    ivec3 cell = ivec3(floor(x));
    vec3 f = x - vec3(cell);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);   // quintic fade

    float n[8];
    for (int c = 0; c < 2; ++c)
    for (int b = 0; b < 2; ++b)
    for (int a = 0; a < 2; ++a) {
        vec3 g = hash3(cell + ivec3(a, b, c), period, seed) * 2.0 - 1.0;
        n[a + 2 * b + 4 * c] = dot(g, f - vec3(a, b, c)) / max(length(g), 1e-5);
    }

    return mix(mix(mix(n[0], n[1], u.x), mix(n[2], n[3], u.x), u.y),
               mix(mix(n[4], n[5], u.x), mix(n[6], n[7], u.x), u.y), u.z);
}

float perlin01(vec3 p, int period, uint seed) {
    return clamp(0.5 + 0.5 * PERLIN_GAIN * perlin(p, period, seed), 0.0, 1.0);
}

// Octaves double the period (and halve the weight), so every octave tiles on its own.
float perlinFbm(vec3 p, int basePeriod, int octaves, uint seed) {
    float sum = 0.0, amp = 1.0, total = 0.0;
    int period = basePeriod;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * perlin01(p, period, seed + uint(o));
        total += amp;
        amp *= 0.5;
        period *= 2;
    }
    return sum / total;
}
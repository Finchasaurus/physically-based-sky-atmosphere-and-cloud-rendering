#version 460 core

in vec2 vUV;
out vec4 fragColor;

uniform vec2 uRes;
uniform vec3 uSunDir; // normalized, y is up
uniform float uYaw;
uniform float uPitch;
uniform float uCamHeight; // meters above ground
uniform int uCloudsEnabled;

layout (binding = 4) uniform sampler2D uTransmittanceLut;
layout (binding = 5) uniform sampler3D uScatteringRay;
layout (binding = 6) uniform sampler3D uScatteringMie;

#include "atmosphere_common.glsl"
#include "../clouds/cloud_common.glsl"

const float SUN_ANGULAR_RADIUS = 0.0046 * 9.0; // radians
const vec3 SUN_ILLUMINANCE = vec3(20.0);
const float MIE_G = 0.8;
const vec3 GROUND_ALBEDO = vec3(0.1, 0.2, 0.1);
const float EXPOSURE = 0.6;

const float CLOUD_SIGMA = 0.001;
const int CLOUD_STEPS = 64;
const float CLOUD_MAX_DISTANCE = 150e3;

const float PHASE_G0 = 0.8;
const float PHASE_G1 = -0.5;
const float PHASE_W = 0.3;

const float AMBIENT_SCALE = 0.5;
const float AMBIENT_DESAT = 0.5;
const float AMBIENT_BOUNCE = 0.3;

const int SHADOW_STEPS = 4;
const float SHADOW_BASE = 150.0;
const float SHADOW_GROWTH = 2.0;

float phaseRayleigh(float cosTheta) {
    return 3.0 / (16.0 * PI) * (1.0 + cosTheta * cosTheta);
}

float phaseHG(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * cosTheta, 1.5));
}

float phaseDual(float cosTheta) {
    return mix(phaseHG(cosTheta, PHASE_G0), phaseHG(cosTheta, PHASE_G1), PHASE_W);
}

// Transmittance from height h to the top of the atmosphere along cosV.
vec3 transmittanceToTop(float h, float cosV) {
    vec2 uv = transmittanceUv(h, cosV, vec2(textureSize(uTransmittanceLut, 0)));
    return textureLod(uTransmittanceLut, uv, 0.0).rgb;
}

vec3 skyRadiance(float h, float cosV, float cosS, float cosTheta) {
    vec3 uvw = scatteringUvw(h, cosV, cosS, vec3(textureSize(uScatteringRay, 0)));
    vec3 lutRay = textureLod(uScatteringRay, uvw, 0.0).rgb;
    vec3 lutMie = textureLod(uScatteringMie, uvw, 0.0).rgb;
    return (lutRay * phaseRayleigh(cosTheta) + lutMie * phaseHG(cosTheta, MIE_G)) * SUN_ILLUMINANCE;
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 toCloudPos(vec3 p) {
    return vec3(p.x, length(p) - R_EARTH, p.z);
}

bool cloudSegment(vec3 ro, vec3 rd, out float t0, out float t1) {
    float r = length(ro);
    vec2 inner = raySphere(ro, rd, R_EARTH + CLOUD_BASE);
    vec2 outer = raySphere(ro, rd, R_EARTH + CLOUD_TOP);

    t0 = 0.0;
    t1 = 0.0;

    if (outer.y < 0.0) return false;

    if (r < R_EARTH + CLOUD_BASE) {
        t0 = inner.y;
        t1 = outer.y;
    } else if (r < R_EARTH + CLOUD_TOP) {
        t1 = (inner.x > 0.0) ? inner.x : outer.y;
    } else {
        if (outer.x < 0.0) return false;

        t0 = outer.x;
        t1 = (inner.x > 0.0) ? inner.x : outer.y;
    }

    return t1 > t0;
}

vec3 sunIlluminance(vec3 q, float jitter) {
    if (raySphere(q, uSunDir, R_EARTH).x > 0.0) return vec3(0.0);

    float r = length(q);
    vec3 atmos = transmittanceToTop(r - R_EARTH, dot(q / r, uSunDir));

    float tau = 0.0;
    float travelled = 0.0;
    float len = SHADOW_BASE;

    for (int i = 0; i < SHADOW_STEPS; i++) {
        vec3 sp = q + uSunDir * (travelled + len * jitter);
        tau += CLOUD_SIGMA * cloudDensity(toCloudPos(sp), false) * len;
        travelled += len;
        len *= SHADOW_GROWTH;
    }

    return SUN_ILLUMINANCE * atmos * exp(-tau);
}

struct CloudResult {
    vec3 L; // iontegrated scattered luminance
    float T;  // transmittance through layer
    float meanDepth; // transmittence-weighted mean sample distance
};

CloudResult marchClouds(vec3 ro, vec3 rd) {
    CloudResult res;
    res.L = vec3(0.0);
    res.T = 1.0;
    res.meanDepth = 0.0;

    float t0, t1;

    if (!cloudSegment(ro, rd, t0, t1)) return res;
    t1 = min(t1, t0 + CLOUD_MAX_DISTANCE);

    float ds = (t1 - t0) / float(CLOUD_STEPS);
    float jitt = ign(gl_FragCoord.xy);
    float phase = phaseDual(dot(rd, uSunDir));

    float midH = 0.5 * (CLOUD_BASE + CLOUD_TOP);
    vec3 ambient = skyRadiance(midH, 1.0, uSunDir.y, uSunDir.y);
    ambient = mix(ambient, vec3(dot(ambient, vec3(0.2126, 0.7152, 0.0722))), AMBIENT_DESAT) * AMBIENT_SCALE;

    vec3 L = vec3(0.0);
    float T = 1.0;
    float depthSum = 0.0;
    float weightSum = 0.0;

    for (int i = 0; i < CLOUD_STEPS; i++) {
        float t = t0 + (i + jitt) * ds;
        vec3 p = ro + rd * t;
        vec3 pos = toCloudPos(p);

        float den = cloudDensity(pos, true);
        if (den <= 0.0) continue;

        float sigma = CLOUD_SIGMA * den;
        float hN = (pos.y - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);

        vec3 sun = sunIlluminance(p, fract(jitt + i * 0.618034)) * phase;
        vec3 amb = ambient * mix(AMBIENT_BOUNCE, 1.0, hN);

        vec3 S = sigma * (sun + amb);
        float stepT = exp(-sigma * ds);

        vec3 integ = (S - S * stepT) / max(sigma, 1e-7);
        L += T * integ;

        depthSum += T * t;
        weightSum += T;

        T *= stepT;
        if (T < 0.005) break;
    }

    res.L = L;
    res.T = T;
    res.meanDepth = weightSum > 0.0 ? depthSum / weightSum : t0;
    return res;
}

void main() {
    vec2 ndc = vUV * 2.0 - 1.0;
    ndc.x *= uRes.x / uRes.y;

    vec3 fwd = vec3(cos(uPitch) * sin(uYaw), sin(uPitch), cos(uPitch) * cos(uYaw));
    vec3 right = normalize(cross(fwd, vec3(0, 1, 0)));
    vec3 up = cross(right, fwd);
    float tanHalfFov = tan(radians(70.0) * 0.5);
    vec3 rd = normalize(fwd + (ndc.x * right + ndc.y * up) * tanHalfFov);

    float h = uCamHeight;
    vec3 ro = vec3(0.0, R_EARTH + h, 0.0);

    float cosTheta = dot(rd, uSunDir);
    vec3 Lscat = skyRadiance(h, rd.y, uSunDir.y, cosTheta);
    vec3 L = Lscat;

    vec2 earth = raySphere(ro, rd, R_EARTH);
    bool hitGround = earth.x > 0.0;

    if (hitGround) {
        vec3 pg = ro + rd * earth.x;
        vec3 n = normalize(pg);
        vec3 Tcg = min(
            transmittanceToTop(0.0, dot(n, -rd)) / max(transmittanceToTop(h, -rd.y), vec3(1e-6)),
            vec3(1.0)
        );
        float ndl = max(dot(n, uSunDir), 0.0);
        L += Tcg * GROUND_ALBEDO / PI * SUN_ILLUMINANCE * transmittanceToTop(0.0, dot(n, uSunDir)) * ndl;
    } else if (cosTheta > cos(SUN_ANGULAR_RADIUS)) {
        float edge = smoothstep(cos(SUN_ANGULAR_RADIUS), cos(SUN_ANGULAR_RADIUS * 0.8), cosTheta);
        L += edge * transmittanceToTop(h, rd.y) * SUN_ILLUMINANCE * 200.0;
    }

    if (uCloudsEnabled != 0 && !hitGround) {
        CloudResult c = marchClouds(ro, rd);

        if (c.T < 1.0) {
            vec3 pm = ro + rd * c.meanDepth;
            float rm = length(pm);
            float hm = rm - R_EARTH;
            float cosVm = dot(pm / rm, rd);
            float cosSm = dot(pm / rm, uSunDir);

            vec3 Tap = min(
                transmittanceToTop(h, rd.y) / max(
                    transmittanceToTop(hm, cosVm),
                    vec3(1e-6)
                ),
                vec3(1.0)
            );
            vec3 apIn = max(Lscat - Tap * skyRadiance(hm, cosVm, cosSm, cosTheta), vec3(0.0));

            L = L * c.T + (1.0 - c.T) * apIn + Tap * c.L;
        }
    }

    vec3 c = 1.0 - exp(-L * EXPOSURE);
    c = pow(c, vec3(1.0 / 2.2));

    fragColor = vec4(c, 1.0);
}
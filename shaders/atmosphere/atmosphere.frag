#version 460 core

in vec2 vUV;
out vec4 fragColor;

uniform vec2 uRes;
uniform vec3 uSunDir; // normalized, y is up
uniform float uYaw;
uniform float uPitch;
uniform float uCamHeight; // meters above ground

layout (binding = 0) uniform sampler2D uTransmittanceLut;
layout (binding = 1) uniform sampler3D uScatteringRay;
layout (binding = 2) uniform sampler3D uScatteringMie;

#include "atmosphere_common.glsl"

const float SUN_ANGULAR_RADIUS = 0.0046 * 9.0; // radians
const vec3 SUN_ILLUMINANCE = vec3(20.0);
const float MIE_G = 0.8;
const vec3 GROUND_ALBEDO = vec3(0.1, 0.2, 0.1);

float phaseRayleigh(float cosTheta) {
    return 3.0 / (16.0 * PI) * (1.0 + cosTheta * cosTheta);
}

float phaseHG(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * cosTheta, 1.5));
}

// Transmittance from height h to the top of the atmosphere along cosV.
vec3 transmittanceToTop(float h, float cosV) {
    vec2 uv = transmittanceUv(h, cosV, vec2(textureSize(uTransmittanceLut, 0)));
    return textureLod(uTransmittanceLut, uv, 0.0).rgb;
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

    vec3 uvw = scatteringUvw(h, rd.y, uSunDir.y, vec3(textureSize(uScatteringRay, 0)));
    vec3 lutRay = textureLod(uScatteringRay, uvw, 0.0).rgb;
    vec3 lutMie = textureLod(uScatteringMie, uvw, 0.0).rgb;

    float cosTheta = dot(rd, uSunDir);
    vec3 L = (lutRay * phaseRayleigh(cosTheta) + lutMie * phaseHG(cosTheta, MIE_G)) * SUN_ILLUMINANCE;

    vec2 earth = raySphere(ro, rd, R_EARTH);
    if (earth.x > 0.0) {
        vec3 pg = ro + rd * earth.x;
        vec3 n = normalize(pg);
        vec3 Tcg = min(transmittanceToTop(0.0, dot(n, -rd)) / max(transmittanceToTop(h, -rd.y), vec3(1e-6)), vec3(1.0));
        float ndl = max(dot(n, uSunDir), 0.0);
        L += Tcg * GROUND_ALBEDO / PI * SUN_ILLUMINANCE * transmittanceToTop(0.0, dot(n, uSunDir)) * ndl;
    } else if (cosTheta > cos(SUN_ANGULAR_RADIUS)) {
        L += transmittanceToTop(h, rd.y) * SUN_ILLUMINANCE * 200.0;
    } else {
        float edge = smoothstep(cos(SUN_ANGULAR_RADIUS), cos(SUN_ANGULAR_RADIUS * 0.9), cosTheta);
        L += edge * transmittanceToTop(h, rd.y) * SUN_ILLUMINANCE * 200.0;
    }

    vec3 c = 1.0 - exp(-L * 0.6);
    c = pow(c, vec3(1.0 / 2.2));
    
    fragColor = vec4(c, 1.0);
}
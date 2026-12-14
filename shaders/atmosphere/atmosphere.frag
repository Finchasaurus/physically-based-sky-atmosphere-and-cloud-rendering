#version 460 core

in vec2 vUV;
out vec4 fragColor;

uniform vec2 uRes;
uniform vec3 uSunDir; // normalized, y is up
uniform float uYaw;
uniform float uPitch;
uniform float uCamHeight; // meters above ground
uniform int uCloudsEnabled;

layout (binding = 8) uniform sampler2D uCloudTex;

#include "atmosphere_common.glsl"
#include "atmosphere_lut.glsl"
#include "camera.glsl"

const float SUN_ANGULAR_RADIUS = 0.0046 * 9.0; // radians
const vec3 GROUND_ALBEDO = vec3(0.1, 0.2, 0.1);
const float EXPOSURE = 0.6;

void main() {
    float h = uCamHeight;
    vec3 rd = viewRay(vUV, uRes.x / uRes.y, uYaw, uPitch);
    vec3 ro = vec3(0.0, R_EARTH + h, 0.0);

    float cosTheta = dot(rd, uSunDir);
    vec3 L = skyRadiance(h, rd.y, uSunDir.y, cosTheta);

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
        vec4 cloud = textureLod(uCloudTex, vUV, 0.0);
        L = L * cloud.a + cloud.rgb;
    }

    vec3 c = 1.0 - exp(-L * EXPOSURE);
    c = pow(c, vec3(1.0 / 2.2));

    fragColor = vec4(c, 1.0);
}
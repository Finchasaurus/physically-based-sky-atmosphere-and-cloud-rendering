#version 460 core

in vec2 vUV;
out vec4 fragColor;

uniform vec2 uRes;
uniform vec3 uSunDir; // normalized, y is up
uniform float uYaw;
uniform float uPitch;
uniform float uCamHeight; // meters above ground
uniform int uCloudsEnabled;
uniform float uExposure;
uniform float uLimbDarkening;   // 0 = flat disk, 1 = measured solar limb darkening

layout (binding = 8) uniform sampler2D uCloudTex;

#include "atmosphere_common.glsl"
#include "atmosphere_lut.glsl"
#include "camera.glsl"

const float SUN_ANGULAR_RADIUS = 0.0046 * 9.0; // radians

vec3 sunLimbDarkening(float centerToEdge) {
    float mu = sqrt(max(1.0 - centerToEdge * centerToEdge, 0.0));
    float mu2 = mu * mu;
    float mu3 = mu2 * mu;
    float mu4 = mu2 * mu2;
    float mu5 = mu4 * mu;

    const vec3 a0 = vec3(0.34685, 0.26073, 0.15248);
    const vec3 a1 = vec3(1.37539, 1.27428, 1.38517);
    const vec3 a2 = vec3(-2.04425, -1.30352, -1.49615);
    const vec3 a3 = vec3(2.70493, 1.47085, 1.99886);
    const vec3 a4 = vec3(-1.94290, -0.96618, -1.48155);
    const vec3 a5 = vec3(0.55999, 0.26384, 0.44119);
    const vec3 diskAverage = vec3(0.83599, 0.80015, 0.7596);   // integral of the polynomial over the disk

    vec3 factor = (a0 + a1 * mu + a2 * mu2 + a3 * mu3 + a4 * mu4 + a5 * mu5) / diskAverage;
    return mix(vec3(1.0), factor, uLimbDarkening);
}

void main() {
    float h = uCamHeight;
    vec3 rd = viewRay(vUV, uRes.x / uRes.y, uYaw, uPitch);
    vec3 ro = vec3(0.0, R_EARTH + h, 0.0);

    float cosTheta = dot(rd, uSunDir);
    vec3 sunE = sunOuterIlluminance();
    vec3 L = skyRadianceUnit(h, rd.y, uSunDir.y, cosTheta) * sunE;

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
        L += Tcg * GROUND_ALBEDO / PI * sunE * transmittanceToTop(0.0, dot(n, uSunDir)) * ndl;
    } else if (cosTheta > 0.0) {
        float centerToEdge = length(cross(rd, uSunDir)) / sin(SUN_ANGULAR_RADIUS);

        if (centerToEdge < 1.0) {
            float solidAngle = 2.0 * PI * (1.0 - cos(SUN_ANGULAR_RADIUS));
            float edge = 1.0 - smoothstep(0.9, 1.0, centerToEdge);

            L += edge * sunLimbDarkening(centerToEdge) * sunE / solidAngle * transmittanceToTop(h, rd.y);
        }
    }

    if (uCloudsEnabled != 0 && !hitGround) {
        vec4 cloud = textureLod(uCloudTex, vUV, 0.0);
        L = L * cloud.a + cloud.rgb;
    }

    vec3 c = 1.0 - exp(-L * uExposure);
    c = pow(c, vec3(1.0 / 2.2));

    fragColor = vec4(c, 1.0);
}
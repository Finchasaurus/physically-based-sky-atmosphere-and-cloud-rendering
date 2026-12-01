#version 460 core

in vec2 vUV;
out vec4 fragColor;

uniform vec2 uRes;
uniform vec3 uSunDir; // y is up
uniform float uYaw;
uniform float uPitch;
uniform float uCamHeight; // meters above ground

// Planet + Atmosphere (Table 2 in meters)
const float R_EARTH = 6371e3; // Planet radius
const float R_ATMOS = 6420e3; // Atmo top

const vec3 SIGMA_S_RAY = vec3(5.8e-6, 1.35e-5, 3.31e-5);
const float H_RAY = 8000.0;

const float SIGMA_S_MIE = 2e-6;
const float SIGMA_T_MIE = 1.11 * SIGMA_S_MIE;
const float H_MIE = 1200.0;

const vec3 SIGMA_A_OZONE = vec3(3.426, 8.298, 0.356) * 0.06e-5;

const vec3 SUN_ILLUMINANCE = vec3(20.0);
const float MIE_G = 0.8;
const vec3 GROUND_ALBEDO = vec3(0.1, 0.2, 0.1);

const int VIEW_STEPS = 32;
const int SUN_STEPS = 8;

const float PI = 3.14;

// (near,far) dist or (-1,-1) miss
vec2 raySphere(vec3 o, vec3 d, float r) {
    float b = dot(o, d);
    float c = dot(o, o) - r * r;
    float h = b * b - c;
    if (h < 0.0) return vec2(-1.0);
    h = sqrt(h);
    return vec2(-b - h, -b + h);
}

float phaseRayleigh(float cosTheta) {
    return 3.0 / (16.0 * PI) * (1.0 + cosTheta * cosTheta);
}
float phaseHG(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * cosTheta, 1.5));
}

// extinction at a point + densitites for scatter
void sampleMedium(vec3 p, out vec3 sigmaT, out vec3 scatRay, out float scatMie) {
    float h = length(p) - R_EARTH;
    float dRay = exp(-h / H_RAY);
    float dMie = exp(-h / H_MIE);
    scatRay = SIGMA_S_RAY * dRay;
    scatMie = SIGMA_S_MIE * dMie;
    sigmaT = (SIGMA_S_RAY + SIGMA_A_OZONE) * dRay + SIGMA_T_MIE * dMie;
}

// transmittence from p to sun, 0 if planet block sun
vec3 sunTransmittance(vec3 p) {
    vec2 e = raySphere(p, uSunDir, R_EARTH);
    if (e.x > 0.0) return vec3(0.0);
    float len = raySphere(p, uSunDir, R_ATMOS).y;
    float ds = len / float(SUN_STEPS);
    vec3 tau = vec3(0.0);
    for (int i = 0; i < SUN_STEPS; ++i) {
        vec3 q = p + uSunDir * (float(i) + 0.5) * ds;
        vec3 sT, sR; float sM;
        sampleMedium(q, sT, sR, sM);
        tau += sT * ds;
    }
    return exp(-tau);
}

vec3 integrateSky(vec3 ro, vec3 rd) {
    vec2 atmos = raySphere(ro, rd, R_ATMOS);
    if (atmos.y < 0.0) return vec3(0.0);
    float tStart = max(atmos.x, 0.0);
    float tEnd = atmos.y;

    vec2 earth = raySphere(ro, rd, R_EARTH);
    bool hitGround = earth.x > 0.0;
    if (hitGround) tEnd = min(tEnd, earth.x);

    float ds = (tEnd - tStart) / float(VIEW_STEPS);
    float cosTheta = dot(rd, uSunDir);
    float pR = phaseRayleigh(cosTheta);
    float pM = phaseHG(cosTheta, MIE_G);

    vec3 L = vec3(0.0);
    vec3 T = vec3(1.0);
    for (int i = 0; i < VIEW_STEPS; ++i) {
        vec3 p = ro + rd * (tStart + (float(i) + 0.5) * ds);
        vec3 sigmaT, scatRay; float scatMie;
        sampleMedium(p, sigmaT, scatRay, scatMie);

        // Scattered luminance at this sample: sigma_s * phase * sun * visibility (eq. 1, 3)
        vec3 S = (scatRay * pR + vec3(scatMie) * pM) * SUN_ILLUMINANCE * sunTransmittance(p);

        // Energy-conserving integration over the step (eq. 17)
        vec3 stepT = exp(-sigmaT * ds);
        vec3 sInt = (S - S * stepT) / max(sigmaT, vec3(1e-7));
        L += T * sInt;
        T *= stepT;
    }

    if (hitGround) {
        vec3 pg = ro + rd * tEnd;
        vec3 n = normalize(pg);
        float ndl = max(dot(n, uSunDir), 0.0);
        L += T * GROUND_ALBEDO / PI * SUN_ILLUMINANCE * sunTransmittance(pg) * ndl;
    } else if (cosTheta > cos(0.0046)) {   // sun disk, ~0.53 deg wide
                                           L += T * SUN_ILLUMINANCE * 200.0;
    }
    return L;
}

void main() {
    vec2 ndc = vUV * 2.0 - 1.0;
    ndc.x *= uRes.x / uRes.y;

    vec3 fwd = vec3(cos(uPitch) * sin(uYaw), sin(uPitch), cos(uPitch) * cos(uYaw));
    vec3 right = normalize(cross(fwd, vec3(0, 1, 0)));
    vec3 up = cross(right, fwd);
    float tanHalfFov = tan(radians(70.0) * 0.5);
    vec3 rd = normalize(fwd + (ndc.x * right + ndc.y * up) * tanHalfFov);

    vec3 ro = vec3(0.0, R_EARTH + uCamHeight, 0.0);
    vec3 L = integrateSky(ro, rd);

    // Simple exposure + gamma. Replace with a real tonemapper later.
    vec3 c = 1.0 - exp(-L * 0.6);
    c = pow(c, vec3(1.0 / 2.2));
    fragColor = vec4(c, 1.0);
}
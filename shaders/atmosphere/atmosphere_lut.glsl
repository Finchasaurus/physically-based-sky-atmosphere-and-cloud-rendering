layout (binding = 4) uniform sampler2D uTransmittanceLut;
layout (binding = 5) uniform sampler3D uScatteringRay;
layout (binding = 6) uniform sampler3D uScatteringMie;
layout (binding = 9) uniform sampler3D uScatteringMs;

uniform float uSunZenithIlluminance;

const float MIE_G = 0.8;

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

vec3 sunOuterIlluminance() {
    return vec3(uSunZenithIlluminance) / max(transmittanceToTop(0.0, 1.0), vec3(1e-4));
}

vec3 skyRadianceUnit(float h, float cosV, float cosS, float cosTheta) {
    vec3 uvw = scatteringUvw(h, cosV, cosS, vec3(textureSize(uScatteringRay, 0)));
    vec3 lutRay = textureLod(uScatteringRay, uvw, 0.0).rgb;
    vec3 lutMie = textureLod(uScatteringMie, uvw, 0.0).rgb;
    vec3 lutMs = textureLod(uScatteringMs, uvw, 0.0).rgb;

    return lutRay * phaseRayleigh(cosTheta) + lutMie * phaseHG(cosTheta, MIE_G) + lutMs;
}

vec3 skyRadiance(float h, float cosV, float cosS, float cosTheta) {
    return skyRadianceUnit(h, cosV, cosS, cosTheta) * sunOuterIlluminance();
}
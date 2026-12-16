const float PI = 3.14159265359;

const float R_EARTH = 6371e3; // Planet radius
const float R_ATMOS = 6420e3; // Atmos Top
const float ATMOS_HEIGHT = R_ATMOS - R_EARTH;

const vec3 SIGMA_S_RAY = vec3(5.8e-6, 1.35e-5, 3.31e-5);
const float H_RAY = 8000.0;

const float SIGMA_S_MIE = 2e-6;
const float SIGMA_T_MIE = 1.11 * SIGMA_S_MIE;
const float H_MIE = 1200.0;

const vec3 SIGMA_A_OZONE = vec3(3.426, 8.298, 0.356) * 0.06e-5;

// (near, far) dist or (-1, -1) miss
vec2 raySphere(vec3 o, vec3 d, float r) {
    float len = length(o);
    float b = dot(o, d);
    float c = (len - r) * (len + r);
    float h = b * b - c;

    if (h < 0.0) return vec2(-1.0);
    h = sqrt(h);

    return vec2(-b - h, -b + h);
}

void sampleMedium(float h, out vec3 sigmaT, out vec3 scatRay, out float scatMie) {
    h = max(h, 0.0);
    float dRay = exp(-h / H_RAY);
    float dMie = exp(-h / H_MIE);

    scatRay = SIGMA_S_RAY * dRay;
    scatMie = SIGMA_S_MIE * dMie;
    sigmaT = (SIGMA_S_RAY + SIGMA_A_OZONE) * dRay + SIGMA_T_MIE * dMie;
}

float cosToUnit(float c) {
    return 0.5 * (atan(max(c, -0.45) * tan(1.26 * 0.75)) / 0.75 + (1.0 - 0.26));
}

float unitToCos(float u) {
    return clamp(tan((2.0 * u - 1.0 + 0.26) * 0.75) / tan(1.26 * 0.75), -1.0, 1.0);
}

float cosHorizon(float h) {
    h = max(h, 0.0);
    return -sqrt(h * (2.0 * R_EARTH + h)) / (R_EARTH + h);
}

vec2 transmittanceUv(float h, float cosV, vec2 res) {
    vec2 n = vec2(sqrt(clamp(h / ATMOS_HEIGHT, 0.0, 1.0)), cosToUnit(cosV));
    return (n * (res - 1.0) + 0.5) / res;
}

void transmittanceFromUv(vec2 uv, vec2 res, out float h, out float cosV) {
    vec2 n = clamp((uv * res - 0.5) / (res - 1.0), 0.0, 1.0);
    h = n.x * n.x * ATMOS_HEIGHT;
    cosV = unitToCos(n.y);
}

vec3 scatteringUvw(float h, float cosV, float cosS, vec3 res) {
    float x = sqrt(clamp(h / ATMOS_HEIGHT, 0.0, 1.0));
    float ch = cosHorizon(h);
    float rv = res.y;
    float y;

    if (cosV > ch) {
        float c = max(cosV, ch + 1e-4);
        y = pow(clamp((c - ch) / (1.0 - ch), 0.0, 1.0), 0.2);
        y = 0.5 + 0.5 / rv + y * (rv / 2.0 - 1.0) / rv;
    } else {
        float c = min(cosV, ch - 1e-4);
        y = pow(clamp((ch - c) / (ch + 1.0), 0.0, 1.0), 0.2);
        y = 0.5 / rv + y * (rv / 2.0 - 1.0) / rv;
    }

    float z = cosToUnit(cosS);
    return vec3((x * (res.x - 1.0) + 0.5) / res.x, y, (z * (res.z - 1.0) + 0.5) / res.z);
}

void scatteringFromUvw(vec3 uvw, vec3 res, out float h, out float cosV, out float cosS) {
    float x = clamp((uvw.x * res.x - 0.5) / (res.x - 1.0), 0.0, 1.0);
    h = x * x * ATMOS_HEIGHT;
    float ch = cosHorizon(h);
    float rv = res.y;

    if (uvw.y > 0.5) {
        float t = clamp(uvw.y - (0.5 + 0.5 / rv), 0.0, 1.0) * rv / (rv / 2.0 - 1.0);
        t = pow(t, 5.0);
        cosV = max(ch + t * (1.0 - ch), ch + 1e-4);
    } else {
        float t = clamp(uvw.y - 0.5 / rv, 0.0, 1.0) * rv / (rv / 2.0 - 1.0);
        t = pow(t, 5.0);
        cosV = min(ch - t * (ch + 1.0), ch - 1e-4);
    }

    cosV = clamp(cosV, -1.0, 1.0);
    float z = clamp((uvw.z * res.z - 0.5) / (res.z - 1.0), 0.0, 1.0);
    cosS = unitToCos(z);
}

const vec3 GROUND_ALBEDO = vec3(0.1, 0.2, 0.1);

vec2 multiScatteringUv(float h, float cosS, vec2 res) {
    vec2 n = vec2(clamp(cosS * 0.5 + 0.5, 0.0, 1.0), clamp(h / ATMOS_HEIGHT, 0.0, 1.0));
    return (n * (res - 1.0) + 0.5) / res;
}

void multiScatteringFromUv(vec2 uv, vec2 res, out float h, out float cosS) {
    vec2 n = clamp((uv * res - 0.5) / (res - 1.0), 0.0, 1.0);
    cosS = n.x * 2.0 - 1.0;
    h = n.y * ATMOS_HEIGHT;
}
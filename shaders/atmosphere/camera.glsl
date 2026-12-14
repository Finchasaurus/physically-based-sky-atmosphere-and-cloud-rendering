const float CAMERA_TAN_HALF_FOV = 0.70020753821;   // tan(35 deg) -> 70 degree vertical FOV

void cameraBasis(float yaw, float pitch, out vec3 fwd, out vec3 right, out vec3 up) {
    fwd = vec3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw));
    right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
    up = cross(right, fwd);
}

// uv in [0,1]^2 over the screen -> world space view ray.
vec3 viewRay(vec2 uv, float aspect, float yaw, float pitch) {
    vec3 fwd, right, up;
    cameraBasis(yaw, pitch, fwd, right, up);

    vec2 ndc = uv * 2.0 - 1.0;
    ndc.x *= aspect;
    return normalize(fwd + (ndc.x * right + ndc.y * up) * CAMERA_TAN_HALF_FOV);
}

// Inverse of viewRay: where does world direction `dir` land on screen for this yaw/pitch?
// Returns false if it is behind the camera or off screen.
bool projectToUv(vec3 dir, float aspect, float yaw, float pitch, out vec2 uv) {
    vec3 fwd, right, up;
    cameraBasis(yaw, pitch, fwd, right, up);

    float z = dot(dir, fwd);
    uv = vec2(0.0);
    if (z <= 1e-3) return false;

    vec3 s = dir / z;
    vec2 ndc = vec2(dot(s, right), dot(s, up)) / CAMERA_TAN_HALF_FOV;
    ndc.x /= aspect;
    uv = ndc * 0.5 + 0.5;
    return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}
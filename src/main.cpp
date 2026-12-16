#include <iostream>
#include "glad/glad.h"
#define GLFW_INCLUDE_NONE
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "shader_manager.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"

// Application
constexpr int WIN_WIDTH = 1024;
constexpr int WIN_HEIGHT = 720;
constexpr auto PROJECT_NAME = "Physically Based Sky Atmosphere and Cloud Rendering";

// Atmosphere LUT Sizes
// Compute local sizes are 8x8 and 8x8x4
constexpr int TRANS_W = 64, TRANS_H = 256; // (height, view zenith)
constexpr int SCAT_X = 64, SCAT_Y = 128, SCAT_Z = 32; // (height, view zenith, sun zenith)
constexpr int MS_LUT_SIZE = 32; // multi scattering (sun zenith, height)

// Cloud tex sizes
// Noise compute local size is 4x4x4 and 8x8
constexpr int SHAPE_SIZE = 128; // shape noise: 128^3
constexpr int EROSION_SIZE = 32; // erosion noise: 32^3
constexpr int WEATHER_SIZE = 256; // weather map: 256^2
constexpr int TYPE_W = 32, TYPE_H = 64; // cloud type: (type, height in layer)

// Texture units. The cloud textures (0..3) are declared in cloud_common.glsl, the atmosphere
constexpr GLuint UNIT_WEATHER = 0;
constexpr GLuint UNIT_CLOUD_TYPE = 1;
constexpr GLuint UNIT_SHAPE = 2;
constexpr GLuint UNIT_EROSION = 3;
constexpr GLuint UNIT_TRANSMITTANCE = 4;
constexpr GLuint UNIT_SCATTERING_RAY = 5;
constexpr GLuint UNIT_SCATTERING_MIE = 6;
constexpr GLuint UNIT_CLOUD_HISTORY = 7;
constexpr GLuint UNIT_CLOUD_RESULT = 8;
constexpr GLuint UNIT_SCATTERING_MS = 9;

struct AtmosphereLuts {
    GLuint transmittance = 0;
    GLuint scattering_ray = 0;
    GLuint scattering_mie = 0;
    GLuint multi_scattering = 0;
    GLuint scattering_ms = 0;
};

struct UniformLocations {
    GLint res = -1;
    GLint sun = -1;
    GLint yaw = -1;
    GLint pitch = -1;
    GLint height = -1;
    GLint clouds_enabled = -1;
    GLint exposure = -1;
    GLint sun_illuminance = -1;
    GLint limb_darkening = -1;
};

struct CloudUniformLocations {
    GLint aspect = -1;
    GLint sun = -1;
    GLint yaw = -1;
    GLint pitch = -1;
    GLint prev_yaw = -1;
    GLint prev_pitch = -1;
    GLint height = -1;
    GLint frame = -1;
    GLint blend = -1;
    GLint history_valid = -1;
    GLint cloud_sigma = -1;
    GLint cloud_steps = -1;
    GLint ambient_scale = -1;
    GLint sun_illuminance = -1;
    GLint ms_octaves = 1;
    GLint ms_a = -1;
    GLint ms_b = -1;
    GLint ms_c = -1;
};

struct DebugUniformLocations {
    GLint res = -1;
    GLint mode = -1;
    GLint slice = -1;
};

struct Camera {
    float yaw = 0.0f;
    float pitch = 0.0f;
};

struct Atmosphere {
    float sun_angle = 0.2f;
    float camera_height = 100.0f;
    bool clouds_enabled = true;
};

struct RenderSettings {
    float exposure = 0.6f;
    float sun_illuminance = 17.0f;
    float limb_darkening = 1.0f; // 0 = flat sun disk, 1 = measured solar limb darkening
    float cloud_sigma = 0.001f;
    int cloud_steps = 48;
    float ambient_scale = 0.5f;
    int ms_octaves = 3;
    float ms_a = 0.5f;
    float ms_b = 0.5f;
    float ms_c = 0.5f;
    float history_blend = 0.1f;
    float cloud_resolution_scale = 0.5f;

    bool operator==(const RenderSettings &) const = default;
};

struct CloudTextures {
    GLuint shape = 0;
    GLuint erosion = 0;
    GLuint weather = 0;
    GLuint cloud_type = 0;
};

struct CloudTargets {
    GLuint tex[2] = {0, 0};
    int width = 0;
    int height = 0;
    int current = 0;
    float scale = 1.0f;
};

struct CloudShaders {
    const Shader &shape;
    const Shader &erosion;
    const Shader &weather;
    const Shader &cloud_type;
};

static void APIENTRY gl_debug_callback(GLenum, GLenum, GLuint, const GLenum severity, const GLsizei length,
                                       const GLchar *message, const void *) {
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) {
        return;
    }

    std::cerr << "GL: " << std::string(message, static_cast<size_t>(length)) << std::endl;
}

static void set_sampling(const GLuint tex, const GLint wrap) {
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_S, wrap);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_T, wrap);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_R, wrap);
}

static GLuint make_texture_2d(const int w, const int h, const GLenum format, const GLint wrap) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    glTextureStorage2D(tex, 1, format, w, h);
    set_sampling(tex, wrap);
    return tex;
}

static GLuint make_texture_3d(const int w, const int h, const int d, const GLenum format, const GLint wrap) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_3D, 1, &tex);
    glTextureStorage3D(tex, 1, format, w, h, d);
    set_sampling(tex, wrap);
    return tex;
}

static CloudTargets create_cloud_targets(const int window_w, const int window_h, const float scale) {
    CloudTargets t;
    t.width = std::max(1, static_cast<int>(static_cast<float>(window_w) * scale));
    t.height = std::max(1, static_cast<int>(static_cast<float>(window_h) * scale));
    t.scale = scale;

    for (GLuint &tex: t.tex) {
        tex = make_texture_2d(t.width, t.height, GL_RGBA16F, GL_CLAMP_TO_EDGE);

        constexpr float clear[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        glClearTexImage(tex, 0, GL_RGBA, GL_FLOAT, clear);
    }

    return t;
}

static void destroy_cloud_targets(CloudTargets &t) {
    glDeleteTextures(2, t.tex);
    t = CloudTargets{};
}

// Rebuilds both LUTs. Only needed at startup or when an atmosphere parameter / compute shader changes
static void bake_luts(const Shader &transmittance_cs, const Shader &multiscatter_cs, const Shader &scattering_cs,
                      const AtmosphereLuts &luts) {
    // Pass 1: transmittance
    transmittance_cs.use();
    glBindImageTexture(0, luts.transmittance, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glDispatchCompute((TRANS_W + 7) / 8, (TRANS_H + 7) / 8, 1);

    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    // Pass 2: isotropic multi scattering (samples transmittence lut on unit0)
    multiscatter_cs.use();
    glBindTextureUnit(0, luts.transmittance);
    glBindImageTexture(0, luts.multi_scattering, 0, GL_FALSE, 0,GL_WRITE_ONLY, GL_RGBA16F);
    glDispatchCompute((MS_LUT_SIZE + 7) / 8, (MS_LUT_SIZE + 7) / 8, 1);

    // Pass 3: scattering (transmittence on unit0 multiple on unit1)
    scattering_cs.use();
    glBindTextureUnit(0, luts.transmittance);
    glBindTextureUnit(1, luts.multi_scattering);
    glBindImageTexture(0, luts.scattering_ray, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(1, luts.scattering_mie, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(2, luts.scattering_ms, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glDispatchCompute(SCAT_X / 8, SCAT_Y / 8, SCAT_Z / 4);

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
}

static void bake_clouds(const CloudShaders &clouds, const CloudTextures &tex) {
    clouds.shape.use();
    glBindImageTexture(0, tex.shape, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_R16F);
    glDispatchCompute(SHAPE_SIZE / 4, SHAPE_SIZE / 4, SHAPE_SIZE / 4);

    clouds.erosion.use();
    glBindImageTexture(0, tex.erosion, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_R16F);
    glDispatchCompute(EROSION_SIZE / 4, EROSION_SIZE / 4, EROSION_SIZE / 4);

    // These two are RG16F textures: the image format here must match the shader's layout(rg16f).
    clouds.weather.use();
    glBindImageTexture(0, tex.weather, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F);
    glDispatchCompute(WEATHER_SIZE / 8, WEATHER_SIZE / 8, 1);

    clouds.cloud_type.use();
    glBindImageTexture(0, tex.cloud_type, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F);
    glDispatchCompute(TYPE_W / 8, TYPE_H / 8, 1);

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
}

// create atmos LUT texs
static AtmosphereLuts create_luts() {
    AtmosphereLuts luts;

    luts.transmittance = make_texture_2d(TRANS_W, TRANS_H, GL_RGBA16F, GL_CLAMP_TO_EDGE);
    luts.scattering_ray = make_texture_3d(SCAT_X, SCAT_Y, SCAT_Z, GL_RGBA16F, GL_CLAMP_TO_EDGE);
    luts.scattering_mie = make_texture_3d(SCAT_X, SCAT_Y, SCAT_Z, GL_RGBA16F, GL_CLAMP_TO_EDGE);
    luts.multi_scattering = make_texture_2d(MS_LUT_SIZE, MS_LUT_SIZE, GL_RGBA16F, GL_CLAMP_TO_EDGE);
    luts.scattering_ms = make_texture_3d(SCAT_X, SCAT_Y, SCAT_Z, GL_RGBA16F, GL_CLAMP_TO_EDGE);

    return luts;
}

static CloudTextures create_clouds() {
    CloudTextures clouds;

    clouds.shape = make_texture_3d(SHAPE_SIZE, SHAPE_SIZE, SHAPE_SIZE, GL_R16F, GL_REPEAT);
    clouds.erosion = make_texture_3d(EROSION_SIZE, EROSION_SIZE, EROSION_SIZE, GL_R16F, GL_REPEAT);
    clouds.weather = make_texture_2d(WEATHER_SIZE, WEATHER_SIZE, GL_RG16F, GL_REPEAT);
    clouds.cloud_type = make_texture_2d(TYPE_W, TYPE_H, GL_RG16F, GL_CLAMP_TO_EDGE);

    return clouds;
}

// Inits GLFW and creates OpenGL window
static GLFWwindow *init_window() {
    glfwSetErrorCallback([](const int err, const char *msg) {
        std::cerr << "GLFW error: " << err << " : " << msg << std::endl;
    });

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;
        return nullptr;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow *window = glfwCreateWindow(WIN_WIDTH, WIN_HEIGHT, PROJECT_NAME, nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;

        glfwTerminate();
        return nullptr;
    }

    glfwMakeContextCurrent(window);

    if (!gladLoadGL()) {
        std::cerr << "Failed to load GLAD" << std::endl;

        glfwDestroyWindow(window);
        glfwTerminate();
        return nullptr;
    }

    glEnable(GL_DEBUG_OUTPUT);
    glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
    glDebugMessageCallback(gl_debug_callback, nullptr);

    glViewport(0, 0, WIN_WIDTH, WIN_HEIGHT);

    return window;
}

static void init_imgui(GLFWwindow *window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 460");
}

static bool build_ui(Atmosphere &atmosphere, RenderSettings &settings, int &mode, float &slice,
                     const CloudTargets &targets) {
    bool reset_history = false;
    const ImGuiIO &io = ImGui::GetIO();

    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360.0f, 0.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Controls");

    ImGui::Text("%.1f FPS (%.2f ms)", io.Framerate, 1000.0f / std::max(io.Framerate, 1.0f));
    ImGui::Text("Cloud target: %d x %d", targets.width, targets.height);
    ImGui::TextDisabled("Tab hides this window. The camera ignores the mouse while it is over the UI.");

    if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
        static constexpr const char *modes[] = {
            "Sky + clouds", "Shape noise", "Erosion noise", "Weather map", "Cloud type", "Composed density"
        };
        ImGui::Combo("Mode", &mode, modes, IM_ARRAYSIZE(modes));

        if (mode >= 1 && mode <= 2) {
            ImGui::SliderFloat("Slice", &slice, 0.0f, 1.0f);
        } else if (mode == 5) {
            ImGui::SliderFloat("Height in layer", &slice, 0.0f, 1.0f);
        }
    }

    if (ImGui::CollapsingHeader("Atmosphere", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Clouds", &atmosphere.clouds_enabled);
        ImGui::SliderAngle("Sun angle", &atmosphere.sun_angle, -60.0f, 240.0f);
        ImGui::SliderFloat("Camera height (m)", &atmosphere.camera_height, 1.0f, 20000.0f, "%.0f",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Exposure", &settings.exposure, 0.000001f, 4.0f, "%.2e", ImGuiSliderFlags_Logarithmic);
    }

    if (ImGui::CollapsingHeader("Sun", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Illuminance at zenith", &settings.sun_illuminance, 1.0f, 200000.0f, "%.0f",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Limb darkening", &settings.limb_darkening, 0.0f, 2.0f);

        if (ImGui::Button("Photometric units (120000 lux)")) {
            settings.exposure *= settings.sun_illuminance / 120000.0f;
            settings.sun_illuminance = 120000.0f;
        }
    }

    if (ImGui::CollapsingHeader("Clouds##CloudSettings", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Extinction (1/m)", &settings.cloud_sigma, 0.0001f, 0.05f, "%.4f",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::SliderInt("March steps", &settings.cloud_steps, 8, 128);
        ImGui::SliderFloat("Ambient", &settings.ambient_scale, 0.0f, 2.0f);

        ImGui::SeparatorText("Multiple scattering");
        ImGui::SliderInt("Octaves", &settings.ms_octaves, 1, 4);
        ImGui::SliderFloat("a (scattering)", &settings.ms_a, 0.0f, 1.0f);
        ImGui::SliderFloat("b (extinction)", &settings.ms_b, 0.0f, 1.0f);
        ImGui::SliderFloat("c (phase)", &settings.ms_c, 0.0f, 1.0f);
        ImGui::TextDisabled("a is clamped to b so no octave scatters more than it extinguishes.");
    }

    if (ImGui::CollapsingHeader("Performance", ImGuiTreeNodeFlags_DefaultOpen)) {
        static constexpr float scales[] = {0.25f, 0.5f, 0.75f, 1.0f};
        static constexpr const char *scale_names[] = {
            "Quarter (0.25)", "Half (0.5)", "Three quarter (0.75)", "Full (1.0)"
        };

        int scale_index = 1;
        for (int i = 0; i < 4; i++) {
            if (std::abs(scales[i] - settings.cloud_resolution_scale) < 0.01f) scale_index = i;
        }

        if (ImGui::Combo("Cloud resolution", &scale_index, scale_names, IM_ARRAYSIZE(scale_names))) {
            settings.cloud_resolution_scale = scales[scale_index];
        }

        ImGui::SliderFloat("History blend", &settings.history_blend, 0.02f, 1.0f, "%.2f",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::TextDisabled("Lower = smoother but slower to react. 1 = no accumulation.");

        if (ImGui::Button("Reset history")) {
            reset_history = true;
        }
    }

    ImGui::End();

    return reset_history;
}

// Registers and compiles all atmos shaders
static void init_atmos_shaders(ShaderManager &manager) {
    manager.add("atmosphere", {
                    .vertex = SHADER_DIR "atmosphere/atmosphere.vert",
                    .fragment = SHADER_DIR "atmosphere/atmosphere.frag",
                });

    manager.add("transmittance_lut", {
                    .compute = SHADER_DIR "atmosphere/transmittance_lut.comp",
                });

    manager.add("multiscatter_lut", {
                    .compute = SHADER_DIR "atmosphere/multiscatter_lut.comp",
                });

    manager.add("scattering_lut", {
                    .compute = SHADER_DIR "atmosphere/scattering_lut.comp",
                });
}

static void init_cloud_shaders(ShaderManager &manager) {
    manager.add("noise_shape", {.compute = SHADER_DIR "clouds/noise_shape.comp"});
    manager.add("noise_erosion", {.compute = SHADER_DIR "clouds/noise_erosion.comp"});
    manager.add("weather", {.compute = SHADER_DIR "clouds/weather.comp"});
    manager.add("cloud_type", {.compute = SHADER_DIR "clouds/cloud_type.comp"});
    manager.add("cloud_march", {.compute = SHADER_DIR "clouds/cloud_march.comp"});

    // lamo we're gonna reuse the fullscreen vertex shader
    manager.add("noise_debug", {
                    .vertex = SHADER_DIR "atmosphere/atmosphere.vert",
                    .fragment = SHADER_DIR "clouds/noise_debug.frag",
                });
}

// update cached uniform locs when shader is reloaded
static UniformLocations get_uniform_locs(const GLuint program) {
    return {
        .res = glGetUniformLocation(program, "uRes"),
        .sun = glGetUniformLocation(program, "uSunDir"),
        .yaw = glGetUniformLocation(program, "uYaw"),
        .pitch = glGetUniformLocation(program, "uPitch"),
        .height = glGetUniformLocation(program, "uCamHeight"),
        .clouds_enabled = glGetUniformLocation(program, "uCloudsEnabled"),
        .exposure = glGetUniformLocation(program, "uExposure"),
        .sun_illuminance = glGetUniformLocation(program, "uSunZenithIlluminance"),
        .limb_darkening = glGetUniformLocation(program, "uLimbDarkening"),
    };
}

static CloudUniformLocations get_cloud_uniform_locs(const GLuint program) {
    return {
        .aspect = glGetUniformLocation(program, "uAspect"),
        .sun = glGetUniformLocation(program, "uSunDir"),
        .yaw = glGetUniformLocation(program, "uYaw"),
        .pitch = glGetUniformLocation(program, "uPitch"),
        .prev_yaw = glGetUniformLocation(program, "uPrevYaw"),
        .prev_pitch = glGetUniformLocation(program, "uPrevPitch"),
        .height = glGetUniformLocation(program, "uCamHeight"),
        .frame = glGetUniformLocation(program, "uFrame"),
        .blend = glGetUniformLocation(program, "uBlend"),
        .history_valid = glGetUniformLocation(program, "uHistoryValid"),
        .cloud_sigma = glGetUniformLocation(program, "uCloudSigma"),
        .cloud_steps = glGetUniformLocation(program, "uCloudSteps"),
        .ambient_scale = glGetUniformLocation(program, "uAmbientScale"),
        .sun_illuminance = glGetUniformLocation(program, "uSunZenithIlluminance"),
        .ms_octaves = glGetUniformLocation(program, "uMsOctaves"),
        .ms_a = glGetUniformLocation(program, "uMsA"),
        .ms_b = glGetUniformLocation(program, "uMsB"),
        .ms_c = glGetUniformLocation(program, "uMsC"),
    };
}

static DebugUniformLocations get_debug_uniform_locs(const GLuint program) {
    return {
        .res = glGetUniformLocation(program, "uRes"),
        .mode = glGetUniformLocation(program, "uMode"),
        .slice = glGetUniformLocation(program, "uSlice"),
    };
}

// update cam orientation from cursor pos
static void update_camera(GLFWwindow *window, Camera &camera, const int w, const int h, const bool enabled) {
    if (!enabled || !glfwGetWindowAttrib(window, GLFW_FOCUSED)) {
        return;
    }

    double mx, my;
    glfwGetCursorPos(window, &mx, &my);

    mx = -mx;

    camera.yaw = static_cast<float>(
        (mx / std::max(w, 1) - 0.5) * 2.0 * 3.14
    );

    camera.pitch = std::clamp(
        static_cast<float>(0.5 - my / std::max(h, 1)) * 3.14f,
        -1.5f,
        1.5f
    );
}

// Updates the sun angle from keyboard
static void update_sun(GLFWwindow *window, Atmosphere &atmosphere, const float dt) {
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
        atmosphere.sun_angle -= 0.4f * dt;
    }

    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
        atmosphere.sun_angle += 0.4f * dt;
    }
}

// i forgot glm is here
struct Vec3f {
    float x, y, z;
};

static Vec3f sun_direction(const Atmosphere &atmosphere) {
    const float sx = std::cos(atmosphere.sun_angle);
    const float sy = std::sin(atmosphere.sun_angle);
    constexpr float sz = 0.3f;

    const float inv = 1.0f / std::sqrt(sx * sx + sy * sy + sz * sz);

    return {.x = sx * inv, .y = sy * inv, .z = sz * inv};
}

static void update_uniforms(
    const UniformLocations &loc,
    const Camera &camera,
    const Atmosphere &atmosphere,
    const RenderSettings &settings,
    const int w,
    const int h
) {
    const Vec3f sun = sun_direction(atmosphere);

    glUniform2f(loc.res, static_cast<float>(w), static_cast<float>(h));
    glUniform3f(loc.sun, sun.x, sun.y, sun.z);
    glUniform1f(loc.yaw, camera.yaw);
    glUniform1f(loc.pitch, camera.pitch);
    glUniform1f(loc.height, atmosphere.camera_height);
    glUniform1i(loc.clouds_enabled, atmosphere.clouds_enabled ? 1 : 0);
    glUniform1f(loc.exposure, settings.exposure);
    glUniform1f(loc.sun_illuminance, settings.sun_illuminance);
    glUniform1f(loc.limb_darkening, settings.limb_darkening);
}

static void update_debug_uniforms(
    const DebugUniformLocations &loc,
    const int w,
    const int h,
    const int mode,
    const float slice
) {
    glUniform2f(loc.res, static_cast<float>(w), static_cast<float>(h));
    glUniform1i(loc.mode, mode);
    glUniform1f(loc.slice, slice);
}

static void bind_cloud_textures(const CloudTextures &clouds) {
    glBindTextureUnit(UNIT_WEATHER, clouds.weather);
    glBindTextureUnit(UNIT_CLOUD_TYPE, clouds.cloud_type);
    glBindTextureUnit(UNIT_SHAPE, clouds.shape);
    glBindTextureUnit(UNIT_EROSION, clouds.erosion);
}

static void bind_atmosphere_luts(const AtmosphereLuts &luts) {
    glBindTextureUnit(UNIT_TRANSMITTANCE, luts.transmittance);
    glBindTextureUnit(UNIT_SCATTERING_RAY, luts.scattering_ray);
    glBindTextureUnit(UNIT_SCATTERING_MIE, luts.scattering_mie);
    glBindTextureUnit(UNIT_SCATTERING_MS, luts.scattering_ms);
}

static void render_clouds(
    const Shader &cloud_march_cs,
    const CloudUniformLocations &loc,
    const CloudTargets &targets,
    const AtmosphereLuts &luts,
    const CloudTextures &clouds,
    const Camera &camera,
    const Camera &prev_camera,
    const Atmosphere &atmosphere,
    const RenderSettings &settings,
    const int window_w,
    const int window_h,
    const int frame,
    const float blend,
    const bool history_valid
) {
    cloud_march_cs.use();

    const Vec3f sun = sun_direction(atmosphere);

    glUniform1f(loc.aspect, static_cast<float>(window_w) / static_cast<float>(std::max(window_h, 1)));
    glUniform3f(loc.sun, sun.x, sun.y, sun.z);
    glUniform1f(loc.yaw, camera.yaw);
    glUniform1f(loc.pitch, camera.pitch);
    glUniform1f(loc.prev_yaw, prev_camera.yaw);
    glUniform1f(loc.prev_pitch, prev_camera.pitch);
    glUniform1f(loc.height, atmosphere.camera_height);
    glUniform1i(loc.frame, frame);
    glUniform1f(loc.blend, blend);
    glUniform1i(loc.history_valid, history_valid ? 1 : 0);
    glUniform1f(loc.cloud_sigma, settings.cloud_sigma);
    glUniform1i(loc.cloud_steps, settings.cloud_steps);
    glUniform1f(loc.ambient_scale, settings.ambient_scale);
    glUniform1f(loc.sun_illuminance, settings.sun_illuminance);
    glUniform1i(loc.ms_octaves, settings.ms_octaves);
    glUniform1f(loc.ms_a, settings.ms_a);
    glUniform1f(loc.ms_b, settings.ms_b);
    glUniform1f(loc.ms_c, settings.ms_c);

    bind_atmosphere_luts(luts);
    bind_cloud_textures(clouds);
    glBindTextureUnit(UNIT_CLOUD_HISTORY, targets.tex[1 - targets.current]);
    glBindImageTexture(0, targets.tex[targets.current], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);

    glDispatchCompute((targets.width + 7) / 8, (targets.height + 7) / 8, 1);

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
}

static void render(const AtmosphereLuts &luts, const CloudTextures &clouds, const CloudTargets &targets,
                   const GLuint vao) {
    bind_atmosphere_luts(luts);
    bind_cloud_textures(clouds);
    glBindTextureUnit(UNIT_CLOUD_RESULT, targets.tex[targets.current]);

    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void render_debug(const CloudTextures &clouds, const GLuint vao) {
    bind_cloud_textures(clouds);

    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void cleanup(GLFWwindow *window, const AtmosphereLuts &luts, const CloudTextures &clouds, CloudTargets &targets,
                    const GLuint vao) {
    glDeleteVertexArrays(1, &vao);

    destroy_cloud_targets(targets);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glDeleteTextures(1, &luts.transmittance);
    glDeleteTextures(1, &luts.scattering_ray);
    glDeleteTextures(1, &luts.scattering_mie);
    glDeleteTextures(1, &luts.multi_scattering);
    glDeleteTextures(1, &luts.scattering_ms);

    glDeleteTextures(1, &clouds.shape);
    glDeleteTextures(1, &clouds.erosion);
    glDeleteTextures(1, &clouds.weather);
    glDeleteTextures(1, &clouds.cloud_type);

    glfwDestroyWindow(window);
    glfwTerminate();
}

int main() {
    GLFWwindow *window = init_window();

    if (!window) {
        return EXIT_FAILURE;
    }

    init_imgui(window);

    ShaderManager shader_manager;
    init_atmos_shaders(shader_manager);
    init_cloud_shaders(shader_manager);
    shader_manager.init_all();

    const Shader &shader = shader_manager.get("atmosphere");
    const Shader &transmittance_cs = shader_manager.get("transmittance_lut");
    const Shader &multiscatter_cs = shader_manager.get("multiscatter_lut");
    const Shader &scattering_cs = shader_manager.get("scattering_lut");

    const Shader &debug_shader = shader_manager.get("noise_debug");
    const Shader &cloud_march_cs = shader_manager.get("cloud_march");
    const CloudShaders cloud_cs{
        .shape = shader_manager.get("noise_shape"),
        .erosion = shader_manager.get("noise_erosion"),
        .weather = shader_manager.get("weather"),
        .cloud_type = shader_manager.get("cloud_type")
    };

    const std::array compute_shaders{
        &transmittance_cs,
        &multiscatter_cs,
        &scattering_cs,
        &cloud_cs.shape,
        &cloud_cs.erosion,
        &cloud_cs.weather,
        &cloud_cs.cloud_type,
        &cloud_march_cs
    };

    for (const Shader *s: compute_shaders) {
        if (!s->id()) {
            std::cerr << "A compute shader failed to build" << std::endl;

            glfwDestroyWindow(window);
            glfwTerminate();
            return EXIT_FAILURE;
        }
    }

    // Create and bake atmosphere LUTs
    const AtmosphereLuts luts = create_luts();
    bake_luts(transmittance_cs, multiscatter_cs, scattering_cs, luts);

    GLuint baked_transmittance_id = transmittance_cs.id();
    GLuint baked_multiscatter_id = multiscatter_cs.id();
    GLuint baked_scattering_id = scattering_cs.id();

    const CloudTextures clouds = create_clouds();
    bake_clouds(cloud_cs, clouds);

    // Remember which program ids the cloud textures were baked with, to detect hot reloads.
    std::array baked_cloud_ids{
        cloud_cs.shape.id(), cloud_cs.erosion.id(), cloud_cs.weather.id(), cloud_cs.cloud_type.id()
    };

    // Initialize rendering state
    GLuint program = 0;
    UniformLocations uniforms;

    GLuint debug_program = 0;
    DebugUniformLocations debug_uniforms;

    GLuint cloud_march_program = 0;
    CloudUniformLocations cloud_uniforms;

    // cloud targets reduced res recreation when win size changes
    int target_window_w = 0;
    int target_window_h = 0;
    CloudTargets cloud_targets;

    // temporal accumulation state
    bool history_valid = false;
    int frame_index = 0;
    Camera prev_camera;
    float prev_sun_angle = 0.0f;
    float prev_cam_height = 0.0f;

    RenderSettings settings;
    RenderSettings prev_settings = settings;
    bool ui_visible = true;
    bool tab_was_down = false;

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);

    Camera camera;
    Atmosphere atmosphere;

    double last = glfwGetTime();

    // 0 = sky + clouds; 1..5 = cloud texture debug view
    int mode = 0;
    float slice = 0.4f;

    constexpr int mode_keys[] = {GLFW_KEY_0, GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3, GLFW_KEY_4, GLFW_KEY_5};
    bool c_was_down = false;

    std::cout << "Keys: 0 sky+clouds | 1 shape | 2 erosion | 3 weather | 4 cloud type | 5 density | "
            "UP/DOWN slice | A/D sun | C toggle clouds" << std::endl;

    while (!glfwWindowShouldClose(window)) {
        // Reload shaders and rebake when compute shaders change
        shader_manager.reload_all();

        if (transmittance_cs.id() != baked_transmittance_id ||
            multiscatter_cs.id() != baked_multiscatter_id ||
            scattering_cs.id() != baked_scattering_id) {
            bake_luts(transmittance_cs, multiscatter_cs, scattering_cs, luts);

            baked_transmittance_id = transmittance_cs.id();
            baked_multiscatter_id = multiscatter_cs.id();
            baked_scattering_id = scattering_cs.id();

            std::cout << "Re-baked atmosphere LUTs!" << std::endl;
        }

        const std::array current_cloud_ids{
            cloud_cs.shape.id(), cloud_cs.erosion.id(), cloud_cs.weather.id(), cloud_cs.cloud_type.id()
        };

        if (current_cloud_ids != baked_cloud_ids) {
            bake_clouds(cloud_cs, clouds);
            baked_cloud_ids = current_cloud_ids;

            std::cout << "Re-baked cloud textures!" << std::endl;
        }

        // Update shader bindings when the render shader changes
        if (
            const GLuint new_program = shader.id();
            new_program != program
        ) {
            program = new_program;
            uniforms = get_uniform_locs(program);

            std::cout << "Updated shader program bindings!" << std::endl;
        }

        if (
            const GLuint new_program = cloud_march_cs.id();
            new_program != cloud_march_program
        ) {
            cloud_march_program = new_program;
            cloud_uniforms = get_cloud_uniform_locs(cloud_march_program);
            history_valid = false;
        }

        if (
            const GLuint new_program = debug_shader.id();
            new_program != debug_program
        ) {
            debug_program = new_program;
            debug_uniforms = get_debug_uniform_locs(debug_program);
        }

        int w, h;
        glfwGetFramebufferSize(window, &w, &h);

        if (w <= 0 || h <= 0) {
            glfwPollEvents();
            continue;
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        const ImGuiIO &io = ImGui::GetIO();

        if (ui_visible && build_ui(atmosphere, settings, mode, slice, cloud_targets)) {
            history_valid = false;
        }

        const double now = glfwGetTime();
        const auto dt = static_cast<float>(now - last);
        last = now;

        if (!io.WantCaptureKeyboard) {
            update_sun(window, atmosphere, dt);

            if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
                slice += 0.25f * dt;
            } else if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
                slice -= 0.25f * dt;
            }

            const bool c_down = glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS;
            if (c_down && !c_was_down) {
                atmosphere.clouds_enabled = !atmosphere.clouds_enabled;
                std::cout << "Clouds " << (atmosphere.clouds_enabled ? "on" : "off") << std::endl;
            }
            c_was_down = c_down;

            const bool tab_down = glfwGetKey(window, GLFW_KEY_TAB) == GLFW_PRESS;
            if (tab_down && !tab_was_down) {
                ui_visible = !ui_visible;
            }
            tab_was_down = tab_down;

            for (int i = 0; i < 6; i++) {
                if (glfwGetKey(window, mode_keys[i]) == GLFW_PRESS && mode != i) {
                    mode = i;
                    std::cout << "Mode: " << i << std::endl;
                }
            }
        }

        slice = std::clamp(slice, 0.0f, 1.0f);

        glViewport(0, 0, w, h);

        update_camera(window, camera, w, h, !io.WantCaptureMouse);

        if (w != target_window_w || h != target_window_h || settings.cloud_resolution_scale != cloud_targets.scale) {
            destroy_cloud_targets(cloud_targets);
            cloud_targets = create_cloud_targets(w, h, settings.cloud_resolution_scale);

            target_window_w = w;
            target_window_h = h;
            history_valid = false;
        }

        if (mode == 0) {
            if (atmosphere.clouds_enabled) {
                const float camera_delta = std::hypot(camera.yaw - prev_camera.yaw, camera.pitch - prev_camera.pitch);
                const float sun_delta = std::abs(atmosphere.sun_angle - prev_sun_angle);
                const bool settings_changed = settings != prev_settings || atmosphere.camera_height !=
                                              prev_cam_height;
                const float max_blend = std::max(0.6f, settings.history_blend);
                float blend = 1.0f;

                if (history_valid) {
                    blend = std::min(max_blend, settings.history_blend + 20.0f * camera_delta + 30.0f * sun_delta);

                    if (settings_changed) {
                        blend = max_blend;
                    }
                }

                cloud_targets.current = 1 - cloud_targets.current;

                render_clouds(cloud_march_cs, cloud_uniforms, cloud_targets, luts, clouds, camera, prev_camera,
                              atmosphere, settings, w, h, frame_index, blend, history_valid);

                history_valid = true;
            } else {
                history_valid = false;
            }

            glUseProgram(program);
            update_uniforms(uniforms, camera, atmosphere, settings, w, h);
            render(luts, clouds, cloud_targets, vao);
        } else {
            history_valid = false;

            glUseProgram(debug_program);
            update_debug_uniforms(debug_uniforms, w, h, mode, slice);
            render_debug(clouds, vao);
        }

        prev_camera = camera;
        prev_sun_angle = atmosphere.sun_angle;
        prev_cam_height = atmosphere.camera_height;
        prev_settings = settings;
        frame_index++;

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanup(window, luts, clouds, cloud_targets, vao);

    return EXIT_SUCCESS;
}

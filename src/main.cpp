#include <iostream>
#include "glad/glad.h"
#define GLFW_INCLUDE_NONE
#include <algorithm>
#include <array>
#include <cmath>
#include <GLFW/glfw3.h>

#include "shader_manager.h"

// Application
constexpr int WIN_WIDTH = 1024;
constexpr int WIN_HEIGHT = 720;
const auto PROJECT_NAME = "Physically Based Sky Atmosphere and Cloud Rendering";

// Atmosphere LUT Sizes
// Compute local sizes are 8x8 and 8x8x4
constexpr int TRANS_W = 64, TRANS_H = 256; // (height, view zenith)
constexpr int SCAT_X = 64, SCAT_Y = 128, SCAT_Z = 32; // (height, view zenith, sun zenith)

// Cloud tex sizes
// Noise compute local size is 4x4x4 and 8x8
constexpr int SHAPE_SIZE = 128; // shape noise: 128^3
constexpr int EROSION_SIZE = 32; // erosion noise: 32^3
constexpr int WEATHER_SIZE = 256; // weather map: 256^2
constexpr int TYPE_W = 32, TYPE_H = 64; // cloud type: (type, height in layer)

struct AtmosphereLuts {
    GLuint transmittance = 0;
    GLuint scattering_ray = 0;
    GLuint scattering_mie = 0;
};

struct UniformLocations {
    GLint res = -1;
    GLint sun = -1;
    GLint yaw = -1;
    GLint pitch = -1;
    GLint height = -1;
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
};

struct CloudTextures {
    GLuint shape = 0;
    GLuint erosion = 0;
    GLuint weather = 0;
    GLuint cloud_type = 0;
};

struct CloudShaders {
    const Shader &shape;
    const Shader &erosion;
    const Shader &weather;
    const Shader &cloud_type;
};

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

static GLuint make_texture_3d(const int w, const int h, const int d, const GLenum format, const GLuint wrap) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_3D, 1, &tex);
    glTextureStorage3D(tex, 1, format, w, h, d);
    set_sampling(tex, wrap);
    return tex;
}

// Rebuilds both LUTs. Only needed at startup or when an atmosphere parameter / compute shader changes
static void bake_luts(const Shader &transmittance_cs, const Shader &scattering_cs, const AtmosphereLuts &luts) {
    // Pass 1: transmittance
    transmittance_cs.use();
    glBindImageTexture(0, luts.transmittance, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glDispatchCompute((TRANS_W + 7) / 8, (TRANS_H + 7) / 8, 1);

    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    // Pass 2: scattering
    scattering_cs.use();
    glBindTextureUnit(0, luts.transmittance);
    glBindImageTexture(0, luts.scattering_ray, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(1, luts.scattering_mie, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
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
    glDebugMessageCallback([](
                       GLenum, GLenum, GLuint,
                       const GLenum severity,
                       const GLsizei len,
                       const GLchar *msg, const void *
                   ) {
                               if (severity != GL_DEBUG_SEVERITY_NOTIFICATION)
                                   std::cerr << "GL: " << std::string(msg, len) << std::endl;
                           }, nullptr);

    glViewport(0, 0, WIN_WIDTH, WIN_HEIGHT);

    return window;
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

    manager.add("scattering_lut", {
                    .compute = SHADER_DIR "atmosphere/scattering_lut.comp",
                });
}

static void init_cloud_shaders(ShaderManager &manager) {
    manager.add("noise_shape", {.compute = SHADER_DIR "clouds/noise_shape.comp"});
    manager.add("noise_erosion", {.compute = SHADER_DIR "clouds/noise_erosion.comp"});
    manager.add("weather", {.compute = SHADER_DIR "clouds/weather.comp"});
    manager.add("cloud_type", {.compute = SHADER_DIR "clouds/cloud_type.comp"});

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
static void update_camera(GLFWwindow *window, Camera &camera, const int w, const int h) {
    if (!glfwGetWindowAttrib(window, GLFW_FOCUSED)) {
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

static void update_uniforms(
    const UniformLocations &loc,
    const Camera &camera,
    const Atmosphere &atmosphere,
    const int w,
    const int h
) {
    const float sx = std::cos(atmosphere.sun_angle);
    const float sy = std::sin(atmosphere.sun_angle);
    constexpr float sz = 0.3f;

    const float inv = 1.0f / std::sqrt(sx * sx + sy * sy + sz * sz);

    glUniform2f(loc.res, static_cast<float>(w), static_cast<float>(h));
    glUniform3f(loc.sun, sx * inv, sy * inv, sz * inv);
    glUniform1f(loc.yaw, camera.yaw);
    glUniform1f(loc.pitch, camera.pitch);
    glUniform1f(loc.height, atmosphere.camera_height);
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

static void render(const AtmosphereLuts &luts, const GLuint vao) {
    glBindTextureUnit(0, luts.transmittance);
    glBindTextureUnit(1, luts.scattering_ray);
    glBindTextureUnit(2, luts.scattering_mie);

    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void render_debug(const CloudTextures clouds, const GLuint vao) {
    glBindTextureUnit(0, clouds.weather);
    glBindTextureUnit(1, clouds.cloud_type);
    glBindTextureUnit(2, clouds.shape);
    glBindTextureUnit(3, clouds.erosion);

    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void cleanup(GLFWwindow *window, const AtmosphereLuts &luts, const CloudTextures &clouds, const GLuint vao) {
    glDeleteVertexArrays(1, &vao);

    glDeleteTextures(1, &luts.transmittance);
    glDeleteTextures(1, &luts.scattering_ray);
    glDeleteTextures(1, &luts.scattering_mie);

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

    ShaderManager shader_manager;
    init_atmos_shaders(shader_manager);
    init_cloud_shaders(shader_manager);
    shader_manager.init_all();

    const Shader &shader = shader_manager.get("atmosphere");
    const Shader &transmittance_cs = shader_manager.get("transmittance_lut");
    const Shader &scattering_cs = shader_manager.get("scattering_lut");

    const Shader &debug_shader = shader_manager.get("noise_debug");
    const CloudShaders cloud_cs{
        shader_manager.get("noise_shape"),
        shader_manager.get("noise_erosion"),
        shader_manager.get("weather"),
        shader_manager.get("cloud_type")
    };

    const std::array compute_shaders{
        &transmittance_cs,
        &scattering_cs,
        &cloud_cs.shape,
        &cloud_cs.erosion,
        &cloud_cs.weather,
        &cloud_cs.cloud_type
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
    bake_luts(transmittance_cs, scattering_cs, luts);

    GLuint baked_transmittance_id = transmittance_cs.id();
    GLuint baked_scattering_id = scattering_cs.id();

    const CloudTextures clouds = create_clouds();
    bake_clouds(cloud_cs, clouds);

    // Initialize rendering state
    GLuint program = 0;
    UniformLocations uniforms;

    GLuint debug_program = 0;
    DebugUniformLocations debug_uniforms;

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);

    Camera camera;
    Atmosphere atmosphere;

    double last = glfwGetTime();

    // 0 = sky; 1..5 = cloud texture debug view
    int mode = 0;
    float slice = 0.4f;

    constexpr int mode_keys[] = {GLFW_KEY_0, GLFW_KEY_1, GLFW_KEY_2, GLFW_KEY_3, GLFW_KEY_4, GLFW_KEY_5};

    while (!glfwWindowShouldClose(window)) {
        // Reload shaders and rebake LUTs when compute shaders change
        shader_manager.reload_all();

        if (transmittance_cs.id() != baked_transmittance_id ||
            scattering_cs.id() != baked_scattering_id) {
            bake_luts(transmittance_cs, scattering_cs, luts);

            baked_transmittance_id = transmittance_cs.id();
            baked_scattering_id = scattering_cs.id();

            std::cout << "Re-baked atmosphere LUTs!" << std::endl;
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
            const GLuint new_program = debug_shader.id();
            new_program != debug_program
        ) {
            debug_program = new_program;
            debug_uniforms = get_debug_uniform_locs(debug_program);
        }

        // Update frame timing and input
        const double now = glfwGetTime();
        const auto dt = static_cast<float>(now - last);
        last = now;

        update_sun(window, atmosphere, dt);
        if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
            slice += 0.25f * dt;
        } else if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
            slice -= 0.25f * dt;
        }

        for (int i = 0; i < 6; i++) {
            if (glfwGetKey(window, mode_keys[i]) == GLFW_PRESS && mode != i) {
                mode = i;
                std::cout << "Mode: " << i << std::endl;
            }
        }

        int w, h;
        glfwGetFramebufferSize(window, &w, &h);

        glViewport(0, 0, w, h);

        update_camera(window, camera, w, h);

        if (mode == 0) {
            glUseProgram(program);
            update_uniforms(uniforms, camera, atmosphere, w, h);
            render(luts, vao);
        } else {
            glUseProgram(debug_program);
            update_debug_uniforms(debug_uniforms, w, h, mode, slice);
            render_debug(clouds, vao);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanup(window, luts, clouds, vao);

    return EXIT_SUCCESS;
}

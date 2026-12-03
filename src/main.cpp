#include <iostream>
#include "glad/glad.h"
#define GLFW_INCLUDE_NONE
#include <algorithm>
#include <cmath>
#include <GLFW/glfw3.h>

#include "shader_manager.h"

constexpr int WIN_WIDTH = 1024;
constexpr int WIN_HEIGHT = 720;
const auto PROJECT_NAME = "Physically Based Sky Atmosphere and Cloud Rendering";

constexpr int TRANS_W = 64, TRANS_H = 256; // (height, view zenith)
constexpr int SCAT_X = 64, SCAT_Y = 128, SCAT_Z = 32; // (height, view zenith, sun zenith)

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

struct Camera {
    float yaw = 0.0f;
    float pitch = 0.0f;
};

struct Atmosphere {
    float sun_angle = 0.2f;
    float camera_height = 100.0f;
};

static void set_lut_sampling(const GLuint tex) {
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
}

static GLuint make_texture_2d(const int w, const int h) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    glTextureStorage2D(tex, 1, GL_RGBA16F, w, h);
    set_lut_sampling(tex);
    return tex;
}

static GLuint make_texture_3d(const int w, const int h, const int d) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_3D, 1, &tex);
    glTextureStorage3D(tex, 1, GL_RGBA16F, w, h, d);
    set_lut_sampling(tex);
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

// create atmos LUT texs
static AtmosphereLuts create_luts() {
    AtmosphereLuts luts;

    luts.transmittance = make_texture_2d(TRANS_W, TRANS_H);
    luts.scattering_ray = make_texture_3d(SCAT_X, SCAT_Y, SCAT_Z);
    luts.scattering_mie = make_texture_3d(SCAT_X, SCAT_Y, SCAT_Z);

    return luts;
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

    glViewport(0, 0, WIN_WIDTH, WIN_HEIGHT);

    return window;
}

// Registers and compiles all atmos shaders
static void init_shaders(ShaderManager &manager) {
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

    manager.init_all();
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

static void render(const AtmosphereLuts &luts, const GLuint vao) {
    glBindTextureUnit(0, luts.transmittance);
    glBindTextureUnit(1, luts.scattering_ray);
    glBindTextureUnit(2, luts.scattering_mie);

    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static void cleanup(GLFWwindow *window, const AtmosphereLuts &luts, const GLuint vao) {
    glDeleteVertexArrays(1, &vao);

    glDeleteTextures(1, &luts.transmittance);
    glDeleteTextures(1, &luts.scattering_ray);
    glDeleteTextures(1, &luts.scattering_mie);

    glfwDestroyWindow(window);
    glfwTerminate();
}

int main() {
    GLFWwindow *window = init_window();

    if (!window) {
        return EXIT_FAILURE;
    }

    ShaderManager shader_manager;
    init_shaders(shader_manager);

    const Shader &shader = shader_manager.get("atmosphere");
    const Shader &transmittance_cs = shader_manager.get("transmittance_lut");
    const Shader &scattering_cs = shader_manager.get("scattering_lut");

    if (!transmittance_cs.id() || !scattering_cs.id()) {
        std::cerr << "LUT compute shaders failed to build" << std::endl;

        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    // Create and bake atmosphere LUTs
    const AtmosphereLuts luts = create_luts();
    bake_luts(transmittance_cs, scattering_cs, luts);

    GLuint baked_transmittance_id = transmittance_cs.id();
    GLuint baked_scattering_id = scattering_cs.id();

    // Initialize rendering state
    GLuint program = 0;
    UniformLocations uniforms;

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);

    Camera camera;
    Atmosphere atmosphere;

    double last = glfwGetTime();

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
        if (const GLuint new_program = shader.id(); new_program != program) {
            program = new_program;
            uniforms = get_uniform_locs(program);

            std::cout << "Updated shader program bindings!" << std::endl;
        }

        // Update frame timing and input
        const double now = glfwGetTime();
        const auto dt = static_cast<float>(now - last);
        last = now;

        update_sun(window, atmosphere, dt);

        int w, h;
        glfwGetFramebufferSize(window, &w, &h);

        glViewport(0, 0, w, h);

        update_camera(window, camera, w, h);

        // Render atmosphere
        glUseProgram(program);
        update_uniforms(uniforms, camera, atmosphere, w, h);
        render(luts, vao);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cleanup(window, luts, vao);

    return EXIT_SUCCESS;
}

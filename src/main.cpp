#include <iostream>
#include "glad/glad.h"
#define GLFW_INCLUDE_NONE
#include <algorithm>
#include <cmath>
#include <GLFW/glfw3.h>

#include "shader_manager.h"

int main() {
    glfwSetErrorCallback([](const int err, const char *msg) {
        std::cerr << "GLFW error: " << err << " : " << msg << std::endl;
    });

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW" << std::endl;

        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    constexpr int WIDTH = 1024;
    constexpr int HEIGHT = 720;

    GLFWwindow *window = glfwCreateWindow(WIDTH, HEIGHT, "Clouds", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window" << std::endl;

        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwMakeContextCurrent(window);

    if (!gladLoadGL()) {
        std::cerr << "Failed to load GLAD" << std::endl;

        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    ShaderManager shader_manager;

    shader_manager.add("atmosphere", {
                           .vertex = SHADER_DIR "atmosphere/atmosphere.vert",
                           .fragment = SHADER_DIR "atmosphere/atmosphere.frag",
                       });

    shader_manager.init_all();

    glViewport(0, 0, WIDTH, HEIGHT);

    const Shader &shader = shader_manager.get("atmosphere");

    GLuint program = 0;

    GLint locRes = -1;
    GLint locSun = -1;
    GLint locYaw = -1;
    GLint locPitch = -1;
    GLint locHeight = -1;

    GLuint vao = 0;
    glGenVertexArrays(1, &vao);

    float sunAngle = 0.2f; // radians above the horizon
    double last = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        shader_manager.reload_all();

        if (const GLuint new_program = shader.id(); new_program != program) {
            program = new_program;

            locRes = glGetUniformLocation(program, "uRes");
            locSun = glGetUniformLocation(program, "uSunDir");
            locYaw = glGetUniformLocation(program, "uYaw");
            locPitch = glGetUniformLocation(program, "uPitch");
            locHeight = glGetUniformLocation(program, "uCamHeight");

            std::cout << "Updated shader program bindings!" << std::endl;
        }

        const double now = glfwGetTime();
        const auto dt = static_cast<float>(now - last);
        last = now;

        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) sunAngle -= 0.4f * dt;
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) sunAngle += 0.4f * dt;

        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);

        static float yaw = 0.0f;
        static float pitch = 0.0f;

        if (glfwGetWindowAttrib(window, GLFW_FOCUSED)) {
            double mx, my;
            glfwGetCursorPos(window, &mx, &my);

            mx = -mx;

            yaw = static_cast<float>(
                (mx / std::max(w, 1) - 0.5) * 2.0 * 3.14
            );

            pitch = std::clamp(
                static_cast<float>(0.5 - my / std::max(h, 1)) * 3.14f,
                -1.5f,
                1.5f
            );
        }

        const float sx = std::cos(sunAngle), sy = std::sin(sunAngle), sz = 0.3f;
        const float inv = 1.0f / std::sqrt(sx * sx + sy * sy + sz * sz);

        glUseProgram(program);
        glUniform2f(locRes, static_cast<float>(w), static_cast<float>(h));
        glUniform3f(locSun, sx * inv, sy * inv, sz * inv);
        glUniform1f(locYaw, yaw);
        glUniform1f(locPitch, pitch);
        glUniform1f(locHeight, 100.0f); // camera 100 m above ground

        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(program);
    glfwDestroyWindow(window);
    glfwTerminate();

    return EXIT_SUCCESS;
}

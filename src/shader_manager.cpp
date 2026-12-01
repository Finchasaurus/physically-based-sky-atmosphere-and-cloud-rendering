//
// Created by 1002643 on 11/30/2026.
//

#include "shader_manager.h"

#include <fstream>
#include <utility>

Shader::~Shader() {
    if (program != 0) {
        glDeleteProgram(program);
    }
}

Shader::Shader(Shader &&other) noexcept
    : program(std::exchange(other.program, 0)),
      config(std::move(other.config)),
      vertex_time(std::move(other.vertex_time)),
      fragment_time(std::move(other.fragment_time)) {
}

Shader &Shader::operator=(Shader &&other) noexcept {
    if (this != &other) {
        if (program != 0) {
            glDeleteProgram(program);
        }

        program = std::exchange(other.program, 0);
        config = std::move(other.config);

        vertex_time = std::move(other.vertex_time);
        fragment_time = std::move(other.fragment_time);
    }

    return *this;
}

GLuint Shader::compile_shader(GLenum type, const std::string &path) {
    std::ifstream file(path);

    if (!file) {
        std::cerr << "Failed to open shader: " << path << std::endl;
        return 0;
    }

    std::stringstream buff;
    buff << file.rdbuf();

    const std::string source = buff.str();
    const char *source_ptr = source.c_str();

    GLuint shader = glCreateShader(type);

    glShaderSource(shader, 1, &source_ptr, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (success == GL_FALSE) {
        GLint len = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);

        std::string log(static_cast<std::size_t>(len), '\0');

        glGetShaderInfoLog(shader, len, nullptr, log.data());

        std::cerr << "Shader compilation failed: " << path << "\n" << log << std::endl;

        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

GLuint Shader::link_program(const ShaderConfig &config) {
    std::vector<GLuint> shaders;

    auto compile = [&](GLenum type, const std::string &source) {
        if (source.empty()) {
            return true;
        }

        const GLuint shader = compile_shader(type, source);

        if (shader == 0) {
            return false;
        }

        shaders.push_back(shader);
        return true;
    };

    if (!compile(GL_VERTEX_SHADER, config.vertex) || !compile(GL_FRAGMENT_SHADER, config.fragment)) {
        for (const GLuint shader: shaders) {
            glDeleteShader(shader);
        }

        return 0;
    }

    GLuint program = glCreateProgram();

    for (const GLuint shader: shaders) {
        glAttachShader(program, shader);
    }

    glLinkProgram(program);

    GLint success = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &success);

    if (success == GL_FALSE) {
        GLint len = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &len);

        std::string log(static_cast<std::size_t>(len), '\0');

        glGetProgramInfoLog(program, len, nullptr, log.data());

        std::cerr << "Shader linking failed: " << log << std::endl;

        glDeleteProgram(program);
        program = 0;
    }

    for (const GLuint shader: shaders) {
        glDeleteShader(shader);
    }

    return program;
}

void Shader::update_file_times() {
    auto update = [](const std::string &path, FileTime &file) {
        file.path = path;

        if (!path.empty()) {
            file.time = std::filesystem::last_write_time(path);
        }
    };

    update(config.vertex, vertex_time);
    update(config.fragment, fragment_time);
}

bool Shader::files_changed() const {
    auto changed = [](const FileTime &file) {
        if (file.path.empty()) {
            return false;
        }

        std::error_code ec;

        const auto current = std::filesystem::last_write_time(file.path, ec);

        return ec || current != file.time;
    };

    return changed(vertex_time) || changed(fragment_time);
}

bool Shader::load() {
    const GLuint new_program = link_program(config);

    if (new_program == 0) {
        return false;
    }

    // Only replace the existing program after successful linking.
    const GLuint old_program = program;
    program = new_program;

    if (old_program != 0) {
        glDeleteProgram(old_program);
    }

    try {
        update_file_times();
    } catch (const std::filesystem::filesystem_error &e) {
        std::cerr << "Failed to update shader timestamps: " << e.what() << std::endl;
    }

    return true;
}

bool Shader::reload_if_needed(const std::string &name) {
    if (!files_changed()) {
        return false;
    }

    if (load()) {
        std::cout << "Reloaded shader: " << name << std::endl;
    } else {
        std::cout << "Failed to reload shader: " << name << std::endl;
    }

    return true;
}

void Shader::use() const {
    glUseProgram(program);
}

void ShaderManager::add(const std::string &name, const ShaderConfig &config) {
    Shader shader;
    shader.config = config;

    shaders.insert_or_assign(name, std::move(shader));
}

const Shader &ShaderManager::get(const std::string &name) const {
    return shaders.at(name);
}

void ShaderManager::init_all() {
    for (auto &[name, shader]: shaders) {
        if (!shader.load()) {
            std::cerr << "Failed to load shader: "
                    << name << std::endl;
        }
    }
}

void ShaderManager::reload_all() {
    for (auto &[name, shader]: shaders) {
        shader.reload_if_needed(name);
    }
}

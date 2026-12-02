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
      deps(std::move(other.deps)) {
}

Shader &Shader::operator=(Shader &&other) noexcept {
    if (this != &other) {
        if (program != 0) {
            glDeleteProgram(program);
        }

        program = std::exchange(other.program, 0);
        config = std::move(other.config);
        deps = std::move(other.deps);
    }

    return *this;
}

bool Shader::read_source(
    const std::filesystem::path &path,
    std::string &out,
    std::vector<FileTime> &deps,
    const int depth
) {
    if (depth > 16) {
        std::cerr << "#include nesting too deep (cycle?) at: " << path.string() << std::endl;
        return false;
    }

    // Register the file before opening it, so a file that doesn't exist yet is still watched and triggers a reload once it appears.
    const int index = static_cast<int>(deps.size());
    std::error_code ec;
    const auto time = std::filesystem::last_write_time(path, ec);
    deps.push_back({path.string(), ec ? std::filesystem::file_time_type::min() : time});

    std::ifstream file(path);

    if (!file) {
        std::cerr << "Failed to open shader: " << path.string() << std::endl;
        return false;
    }

    std::string line;
    int line_no = 0;

    while (std::getline(file, line)) {
        ++line_no;

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        const auto first = line.find_first_not_of(" \t");

        if (first != std::string::npos && line.compare(first, 8, "#include") == 0) {
            const auto q0 = line.find('"', first);
            const auto q1 = q0 == std::string::npos ? q0 : line.find('"', q0 + 1);

            if (q1 == std::string::npos) {
                std::cerr << path.string() << "(" << line_no << "): malformed #include: " << line << std::endl;
                return false;
            }

            const std::filesystem::path include_path = path.parent_path() / line.substr(q0 + 1, q1 - q0 - 1);

            // Included file's index is whatever deps.size() is right now.
            out += "#line 1 " + std::to_string(deps.size()) + "\n";

            if (!read_source(include_path, out, deps, depth + 1)) {
                return false;
            }

            // Resume the parent: its next line is line_no + 1.
            out += "#line " + std::to_string(line_no + 1) + " " + std::to_string(index) + "\n";
        } else {
            out += line;
            out += '\n';
        }
    }

    return true;
}

GLuint Shader::compile_shader(const GLenum type, const std::string &path, std::vector<FileTime> &deps) {
    std::string source;

    if (!read_source(path, source, deps, 0)) {
        return 0;
    }

    const char *source_ptr = source.c_str();

    const GLuint shader = glCreateShader(type);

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
        std::cerr << "Source file indices (the number before the parenthesis in the log):\n";

        for (std::size_t i = 0; i < deps.size(); ++i) {
            std::cerr << "  " << i << " = " << deps[i].path << "\n";
        }
        std::cerr << std::flush;

        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

GLuint Shader::link_program(const ShaderConfig &config, std::vector<FileTime> &deps) {
    std::vector<GLuint> shaders;

    auto compile = [&](const GLenum type, const std::string &source) {
        if (source.empty()) {
            return true;
        }

        const GLuint shader = compile_shader(type, source, deps);

        if (shader == 0) {
            return false;
        }

        shaders.push_back(shader);
        return true;
    };

    bool ok;

    if (!config.compute.empty()) {
        ok = compile(GL_COMPUTE_SHADER, config.compute);
    } else {
        ok = compile(GL_VERTEX_SHADER, config.vertex) && compile(GL_FRAGMENT_SHADER, config.fragment);
    }

    if (!ok) {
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

bool Shader::files_changed() const {
    for (const auto &[path, time]: deps) {
        std::error_code ec;

        const auto current = std::filesystem::last_write_time(path, ec);

        if (ec) {
            if (time != std::filesystem::file_time_type::min()) return true;
        } else if (current != time) {
            return true;
        }
    }

    return false;
}

bool Shader::load() {
    std::vector<FileTime> new_deps;
    const GLuint new_program = link_program(config, new_deps);

    deps = std::move(new_deps);

    if (new_program == 0) {
        return false;
    }

    const GLuint old_program = program;
    program = new_program;

    if (old_program != 0) {
        glDeleteProgram(old_program);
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
            std::cerr << "Failed to load shader: " << name << std::endl;
        }
    }
}

void ShaderManager::reload_all() {
    for (auto &[name, shader]: shaders) {
        shader.reload_if_needed(name);
    }
}

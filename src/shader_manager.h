//
// Created by 1002643 on 11/30/2026.
//

#ifndef CLOUDS_SHADER_MANAGER_H
#define CLOUDS_SHADER_MANAGER_H
#include <filesystem>
#include <string>
#include <unordered_map>
#include <iostream>
#include <vector>

#include "glad/glad.h"


struct ShaderConfig {
    std::string vertex;
    std::string fragment;
    std::string geometry;
    std::string tess_control;
    std::string tess_eval;
    // Compute-only program: set just this one and leave the others empty
    std::string compute;
};

class Shader {
public:
    Shader() = default;

    ~Shader();

    Shader(const Shader &) = delete;

    Shader &operator=(const Shader &) = delete;

    Shader(Shader &&other) noexcept;

    Shader &operator=(Shader &&other) noexcept;

    GLuint program = 0;
    ShaderConfig config;

    bool load();

    bool reload_if_needed(const std::string &name);

    void use() const;

    [[nodiscard]] GLuint id() const { return program; }

private:
    struct FileTime {
        std::string path;
        std::filesystem::file_time_type time;
    };

    std::vector<FileTime> deps;

    static GLuint compile_shader(GLenum type, const std::string &path, std::vector<FileTime> &deps);

    static GLuint link_program(const ShaderConfig &config, std::vector<FileTime> &deps);

    static bool read_source(
        const std::filesystem::path &path,
        std::string &out,
        std::vector<FileTime> &deps,
        int depth
    );

    [[nodiscard]] bool files_changed() const;
};

class ShaderManager {
public:
    void add(const std::string &name, const ShaderConfig &config);

    const Shader &get(const std::string &name) const;

    void init_all();

    void reload_all();

private:
    std::unordered_map<std::string, Shader> shaders;
};


#endif //CLOUDS_SHADER_MANAGER_H

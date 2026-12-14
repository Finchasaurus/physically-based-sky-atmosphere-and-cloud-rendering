cmake_minimum_required(VERSION 3.24)

project(clouds
        VERSION 1.0
        LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

# GLFW
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.5.1
        GIT_SHALLOW TRUE
)

# GLM
FetchContent_Declare(
        glm
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG 1.0.2
        GIT_SHALLOW TRUE
)

# Dear ImGui
FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG v1.91.9
        GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(glfw glm imgui)

add_library(imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(imgui PUBLIC
        ${imgui_SOURCE_DIR}
)

target_link_libraries(imgui PUBLIC glfw)

# GLAD 2 (generated locally)
add_library(glad STATIC
        extern/glad/src/glad.c
)

target_include_directories(glad PUBLIC
        extern/glad/include
)

# Slang SDK
FetchContent_Declare(
        slang_sdk
        URL https://github.com/shader-slang/slang/releases/download/v2026.23/slang-2026.23-windows-x86_64.zip
)

FetchContent_MakeAvailable(slang_sdk)

find_package(slang CONFIG REQUIRED
        PATHS "${slang_sdk_SOURCE_DIR}/cmake"
        NO_DEFAULT_PATH
)

# Project sources
file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS
        src/*.cpp
)

add_executable(${PROJECT_NAME} ${SRC_FILES})

target_include_directories(${PROJECT_NAME} PRIVATE
        include
)

target_link_libraries(${PROJECT_NAME} PRIVATE
        glfw
        glad
        imgui
        glm::glm
        slang::slang
)

add_custom_command(TARGET clouds POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${slang_sdk_SOURCE_DIR}/bin/slang.dll"
        "$<TARGET_FILE_DIR:clouds>"
)

target_compile_definitions(${PROJECT_NAME} PRIVATE SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders/")
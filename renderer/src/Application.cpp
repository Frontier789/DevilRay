#include "Application.hpp"

#include "Log.hpp"
#include "Renderer.hpp"
#include "Shaders.hpp"
#include "Utils.hpp"
#include "device/DevUtils.hpp"
#include "models/Matrix.hpp"
#include "models/Mesh.hpp"
#include "tracing/Camera.hpp"
#include "tracing/EnvironmentMap.hpp"
#include "tracing/TriangleMesh.hpp"

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>

void glfwErrorCallback(int error, const char* description) {
    logging::error("GLFW error {}: {}", error, description);
}

void GLAPIENTRY
oglErrorCallback(GLenum source,
                 GLenum type,
                 GLuint id,
                 GLenum severity,
                 GLsizei length,
                 const GLchar* message,
                 const void* userParam )
{
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION)
    {
        return;
    }

    const auto level = type == GL_DEBUG_TYPE_ERROR ? logging::Level::Error : logging::Level::Warn;
    logging::log(level, "OpenGL: {} (type 0x{:x}, severity 0x{:x})", message, type, severity);
}

void initOGLDebug()
{
    glEnable(GL_DEBUG_OUTPUT);
    glDebugMessageCallback(oglErrorCallback, 0);
}

void setGLVersion()
{
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
}

void initGLFW()
{
    logging::trace("initGLFW");

    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        logging::error("Failed to initialize GLFW");
        std::exit(1);
    }

    setGLVersion();
}

void initGLEW(GLFWwindow *window)
{
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        logging::error("Failed to initialize GLEW");
        glfwDestroyWindow(window);
        glfwTerminate();
        std::exit(1);
    }
}

void initIMGUI(GLFWwindow *window)
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");
}

void Application::createWindow()
{
    logging::trace("createWindow");

    window = glfwCreateWindow(resolution.width, resolution.height, "DevilRay", nullptr, nullptr);
    if (!window) {
        logging::error("Failed to create GLFW window");
        glfwTerminate();
        std::exit(1);
    }

    glfwMakeContextCurrent(window);

    initGLEW(window);
    initIMGUI(window);
    initOGLDebug();

    logging::info("OpenGL {}", reinterpret_cast<const char *>(glGetString(GL_VERSION)));
}

TriangleMesh loadMeshAndPrint(const std::string &file)
{
    auto mesh = loadMesh(file);
    normalizeMeshSize(mesh);

    logging::info("Loaded mesh '{}' from {}: {} points, {} normals, {} triangles",
        mesh.name, file, mesh.points.size(), mesh.normals.size(), mesh.triangles.size());

    return convertMeshToTris(mesh);
}

void Application::loadMeshes()
{
    logging::trace("loadMeshes");

    auto suzanne = loadMeshAndPrint("models/bunny.obj");
    auto cube = loadMeshAndPrint("models/cube.obj");

    // Create light panel mesh: NxN grid of quads (each as 2 triangles)
    const int N = 3;
    const float totalSize = 0.5f;
    const float padding = totalSize / (N - 1) - 0.1f;
    const float tileSize = (totalSize - (N - 1) * padding) / N;

    Mesh mesh;
    mesh.name = "lightPanel";
    mesh.normals.push_back(Vec3{0, -1, 0});

    for (int x = 0; x < N; ++x) {
        for (int y = 0; y < N; ++y) {
            const float cx = totalSize * -0.5f + (tileSize + padding) * x + tileSize * 0.5f;
            const float cy = totalSize * -0.5f + (tileSize + padding) * y + tileSize * 0.5f;
            const float half = tileSize * 0.5f;

            const auto baseIndex = static_cast<int32_t>(mesh.points.size());
            mesh.points.push_back(Vec3{cx - half, 0, cy - half});
            mesh.points.push_back(Vec3{cx + half, 0, cy - half});
            mesh.points.push_back(Vec3{cx + half, 0, cy + half});
            mesh.points.push_back(Vec3{cx - half, 0, cy + half});

            mesh.triangles.push_back(Triangle{
                Vertex{baseIndex + 0, 0}, Vertex{baseIndex + 1, 0}, Vertex{baseIndex + 2, 0}
            });
            mesh.triangles.push_back(Triangle{
                Vertex{baseIndex + 0, 0}, Vertex{baseIndex + 2, 0}, Vertex{baseIndex + 3, 0}
            });
        }
    }

    logging::info("Created mesh '{}': {} points, {} normals, {} triangles",
        mesh.name, mesh.points.size(), mesh.normals.size(), mesh.triangles.size());

    auto lightPanel = convertMeshToTris(mesh);

    meshes = Meshes{
        .suzanne = std::move(suzanne),
        .cube = std::move(cube),
        .lightPanel = std::move(lightPanel),
    };
}

GLuint createTexture(Size2i resolution)
{
    GLuint texture;
    glCreateTextures(GL_TEXTURE_2D, 1, &texture);

    glTextureStorage2D(texture, 1, GL_RGBA8, resolution.width, resolution.height);
    glTextureParameteri(texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    return texture;
}

void Application::createOpenGLObjects()
{
    logging::trace("createOpenGLObjects");

    glObjects.shader = createShaderProgram(fullScreenQuadVertexShader, fullScreenQuadFragmentShader);
    glObjects.texture = createTexture(resolution / render_scale);

    glGenVertexArrays(1, &glObjects.vao);
}

Camera createCamera(
    Size2i resolution,
    Vec3 position,
    const float focal_length_mm,
    const float physical_pixel_size
){
    Camera cam{
        .transform = Matrix4x4f::translation(position * -1),
        .intrinsics = Intrinsics{
            .focal_length = focal_length_mm / 1000.0f,
            .center = Vec2{
                        resolution.width/2.f * physical_pixel_size,
                        resolution.height/2.f * physical_pixel_size,
            }
        },
        .resolution = resolution,
        .physical_pixel_size = Size2f{physical_pixel_size, physical_pixel_size},
    };

    return cam;
}

void Application::initCameraController()
{
    logging::trace("initCameraController");

    cameraController = CameraController{
        .camera = createCamera(resolution / render_scale, Vec3{}, renderOptions.focal_length_mm, physical_pixel_size),
        .target = Vec3{0,0,2},
        .pitch = 0,
        .yaw = 0,
        .distance = 2,
    };
}

void Application::initUiHandler()
{
    logging::trace("initUiHandler");

    uiHandler.currentMouse = ImGui::GetMousePos();
    uiHandler.mouseDown = false;
}

void Application::initRenderer(std::optional<EnvironmentMap> environmentMap)
{
    logging::trace("initRenderer");

    renderer = std::make_unique<Renderer>(resolution / render_scale);

    renderer->setScene(createScene(*meshes, std::move(environmentMap)));
    renderer->setCamera(cameraController.getCamera());
    renderer->setDebug(renderOptions.debug);
    renderer->setEnvironmentMapIntensityScale(renderOptions.environment_map_intensity_scale);

    renderingThread = std::jthread([this]{
        renderWorker();
    });
}

Application::Application()
{
    auto cudaReady = std::async(std::launch::async, []{
        logging::setThreadName("cuda-init");
        printCudaDeviceInfo();
        createCudaContext();
    });
    auto meshesReady = std::async(std::launch::async, [this]{
        logging::setThreadName("meshes");
        loadMeshes();
    });
    auto environmentMapReady = std::async(std::launch::async, []{
        logging::setThreadName("env-map");
        return loadEnvironmentMap("images/meadow_2_4k.hdr");
    });

    initGLFW();

    createWindow();
    createOpenGLObjects();
    initCameraController();
    initUiHandler();

    cudaReady.get();
    meshesReady.get();
    initRenderer(environmentMapReady.get());

    logging::info("Startup finished");
}

Application::~Application()
{
    logging::debug("Stopping the render thread");
    asyncData.renderingShouldStop.store(true, std::memory_order::relaxed);
    renderingThread.join();
    logging::info("Shutting down after {} ray casts", renderer->getTotalCasts());

    glDeleteProgram(glObjects.shader);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();
}

void Application::presentCurrentImage()
{
    glTextureSubImage2D(glObjects.texture, 0, 0, 0, resolution.width / render_scale, resolution.height / render_scale, GL_RGBA, GL_UNSIGNED_BYTE, renderer->getPixels());

    glClearColor(0.2f, 0.3f, 0.3f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindVertexArray(glObjects.vao);
    glUseProgram(glObjects.shader);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, glObjects.texture);

    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

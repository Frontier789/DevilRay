// AI-generated tests (Claude), reviewed by hand before committing.

#include "RenderTestHelpers.hpp"
#include "Renderer.hpp"
#include "Utils.hpp"
#include "tracing/Scene.hpp"

#include <gtest/gtest.h>

#include <utility>

using namespace render_test;

// Exercises the NEE light-selection budget through the whole renderer (NEE, MIS on BSDF hits,
// accumulation). These rely on the renderer's built-in uniform share being non-zero: at zero
// they still pass but no longer cover the uniform strategy.

// The camera looks at a large white-ish wall lit by a large emitter behind the camera, so the
// wall's radiance is exactly albedo * L. A second, more powerful emitter sits behind the wall
// facing away from it: it contributes nothing, but it takes most of the power-based NEE draws
// and half of the uniform ones. The mean stays albedo * L only if the pdf used to weight the
// NEE samples and the MIS weights is the density of the mixture that was actually sampled.
TEST(LightSelectionRenderTest, UnseenDominantEmitterDoesNotBiasTheVisibleLight)
{
    constexpr Size2i resolution{16, 16};
    constexpr int frames = 32;
    constexpr float visible_emission = 0.55f;
    constexpr float hidden_emission = 3 * visible_emission;
    const Vec4 albedo{0.8f, 0.5f, 0.2f, 0};

    Renderer renderer(resolution);
    useDeterministicLinearOutput(renderer);
    renderer.setCamera(cameraFacing(resolution, Vec3{0, 0, 0}, 0.0f, 0.0f));

    Scene scene;
    const int wall = addDiffuse(scene, albedo);
    const int visible_light = addDiffuse(scene, Vec4{0, 0, 0, 0}, Vec4{visible_emission, visible_emission, visible_emission, 0});
    const int hidden_light = addDiffuse(scene, Vec4{0, 0, 0, 0}, Vec4{hidden_emission, hidden_emission, hidden_emission, 0});

    addQuad(scene, Vec3{0, 0, 1}, Vec3{0, 0, -1}, Vec3{1, 0, 0}, 1000.0f, wall);
    addQuad(scene, Vec3{0, 0, -1}, Vec3{0, 0, 1}, Vec3{1, 0, 0}, 1000.0f, visible_light);
    addQuad(scene, Vec3{0, 0, 3}, Vec3{0, 0, 1}, Vec3{1, 0, 0}, 1000.0f, hidden_light);
    renderer.setScene(std::move(scene));

    renderFrames(renderer, frames);

    const auto pixels = accumulatedPixels(renderer, resolution);
    expectEveryPixelFiniteWithSampleCount(pixels, frames);
    expectEstimateMatches(estimateMeanRadiance(pixels), Channels{
        albedo.x * visible_emission, albedo.y * visible_emission, albedo.z * visible_emission});
}

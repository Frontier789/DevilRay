// AI-generated tests (Claude), reviewed by hand before committing.

#include "TracingTestHelpers.hpp"
#include "Utils.hpp"
#include "VectorAssertions.hpp"
#include "tracing/DistributionSamplers.hpp"
#include "tracing/IntersectionImpl.hpp"
#include "tracing/Material.hpp"
#include "tracing/Scene.hpp"
#include "tracing/ShadingUtils.hpp"
#include "tracing/TriangleMesh.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <span>
#include <variant>
#include <vector>

using test::DeterministicRng;
using test::HostObject;
using test::makeHostObject;

namespace
{
    DiffuseMaterial emissiveMaterial(float emission)
    {
        DiffuseMaterial material{};
        material.debug_color = {0, 0, 0, 0};
        material.emission = {emission, emission, emission, 0};
        material.diffuse_reflectance = {0, 0, 0, 0};
        return material;
    }

    RenderInfoView neeBudget(
        float total_radiant_power, int emitter_count, float p_uniform,
        float p_env_map = 0.0f, const int *emitter_objects = nullptr)
    {
        return RenderInfoView{
            .emitter_objects_total_radiant_power = total_radiant_power,
            .p_nee_choose_env_map = p_env_map,
            .p_nee_choose_uniform = p_uniform,
            .emitter_object_count = emitter_count,
            .emitter_objects = emitter_objects,
        };
    }

    // Lambertian emitter power as calculateLightWeights counts it: area * luminance(pi * L).
    float emitterPower(float area, float emission)
    {
        return area * luminance(Vec4{emission, emission, emission, 0} * pi);
    }

    // Two emitters of unequal power with a non-emitter between them in the object list, so a
    // uniform pick that skipped the emitter index list would land on the wrong object.
    // Object i uses material i. Areas 4 and 1, emissions 1 and 3: power shares 4/7 and 3/7.
    struct TwoEmitterScene
    {
        static constexpr int big_light = 0;
        static constexpr int dark_object = 1;
        static constexpr int small_light = 2;

        static constexpr float big_area = 4.0f;
        static constexpr float small_area = 1.0f;
        static constexpr float big_emission = 1.0f;
        static constexpr float small_emission = 3.0f;

        HostObject big = makeHostObject(test::squareMeshXY(1.0f), /*withTriangleSampler=*/true);
        HostObject dark = makeHostObject(test::squareMeshXY(1.0f), /*withTriangleSampler=*/true);
        HostObject small = makeHostObject(test::squareMeshXY(0.5f), /*withTriangleSampler=*/true);

        std::array<TriangleMeshView, 3> objects{};
        std::vector<Material> materials{
            emissiveMaterial(big_emission), emissiveMaterial(0.0f), emissiveMaterial(small_emission)};
        std::vector<int> emitters{big_light, small_light};

        float big_power = emitterPower(big_area, big_emission);
        float small_power = emitterPower(small_area, small_emission);
        float total_power = big_power + small_power;

        AliasTable power_table = generateAliasTable(
            std::vector<float>{big_power / total_power, 0.0f, small_power / total_power});

        TwoEmitterScene()
        {
            dark.material = dark_object;
            dark.transform.p = Vec3{0, 0, 5};
            small.material = small_light;
            small.transform.p = Vec3{10, 0, 0};

            objects = {big.hostView(), dark.hostView(), small.hostView()};
        }

        RenderInfoView budget(float p_uniform) const
        {
            return neeBudget(total_power, static_cast<int>(emitters.size()), p_uniform, 0.0f, emitters.data());
        }

        LightSample draw(const RenderInfoView &info, DeterministicRng &rng) const
        {
            return samplePointOnLights(
                std::span<const TriangleMeshView>{objects}, std::span<const Material>{materials},
                power_table.hostView(), info, rng);
        }

        // Probability that one light-selection draw picks this object under the mixture.
        float selectionProbability(int object, float p_uniform) const
        {
            if (object == dark_object) return 0.0f;
            const float power = object == big_light ? big_power : small_power;
            return p_uniform / emitters.size() + (1 - p_uniform) * power / total_power;
        }
    };

    constexpr std::array<float, 4> uniform_shares{0.0f, 0.25f, 0.75f, 1.0f};
}

// --- misWeightedEmission ---

TEST(MisWeightedEmissionTest, SpecularBounceReturnsRawEmission)
{
    const Vec4 emission{2, 4, 6, 0};
    const Vec4 throughput{1, 0.5f, 0.25f, 0};

    const auto result = misWeightedEmission(emission, throughput, true, MisPdfs{.bsdf_pdf = 5, .nee_pdf = 3});
    test::expectVec4Near(result, {2, 2, 1.5f, 0});
}

TEST(MisWeightedEmissionTest, NonSpecularWeightsByPowerHeuristic)
{
    const Vec4 emission{2, 4, 6, 0};
    const Vec4 throughput{1, 1, 1, 0};
    const MisPdfs pdfs{.bsdf_pdf = 3, .nee_pdf = 1};

    const auto result = misWeightedEmission(emission, throughput, false, pdfs);
    const float weight = powerHeuristic(pdfs.bsdf_pdf, pdfs.nee_pdf);
    test::expectVec4Near(result, emission * weight);
}

TEST(MisWeightedEmissionTest, ZeroPdfNonSpecularContributesNothing)
{
    const auto result = misWeightedEmission({2, 4, 6, 0}, {1, 1, 1, 0}, false, MisPdfs{.bsdf_pdf = 0, .nee_pdf = 0});
    test::expectVec4Near(result, {0, 0, 0, 0});
}

// --- computeNeePdf ---

TEST(ComputeNeePdfTest, EmitterPowerShareTimesSolidAngleConversion)
{
    constexpr float emission = 0.5f;
    constexpr float total_radiant_power = 10.0f;
    constexpr float distance_to_emitter = 2.0f;
    constexpr float cosine_at_emitter = 1.0f;

    const Material emitter = emissiveMaterial(emission);
    const Vec3 vertexPos{0, 0, 0};
    const Vec3 emitterPos{0, 0, distance_to_emitter};
    const Vec3 emitterNormalFacingVertex{0, 0, -1};
    const RenderInfoView info = neeBudget(total_radiant_power, 1, /*p_uniform=*/0.0f);

    const float nee_pdf = computeNeePdf(vertexPos, emitterPos, emitterNormalFacingVertex, emitter, info, 1.0f);

    const float radiant_exitance_of_lambertian_emitter = emission * pi;
    const float emitter_power_share = radiant_exitance_of_lambertian_emitter / total_radiant_power;
    const float area_to_solid_angle = distance_to_emitter * distance_to_emitter / cosine_at_emitter;
    EXPECT_NEAR(nee_pdf, emitter_power_share * area_to_solid_angle, 1e-6f);
}

TEST(ComputeNeePdfTest, UniformShareAddsOneOverEmitterCountTimesArea)
{
    constexpr float emission = 0.5f;
    constexpr float total_radiant_power = 10.0f;
    constexpr int emitter_count = 3;
    constexpr float emitter_area = 4.0f;
    constexpr float p_uniform = 0.25f;
    constexpr float distance_to_emitter = 2.0f;

    const RenderInfoView info = neeBudget(total_radiant_power, emitter_count, p_uniform);
    const float nee_pdf = computeNeePdf(
        {0, 0, 0}, {0, 0, distance_to_emitter}, {0, 0, -1}, emissiveMaterial(emission), info, emitter_area);

    const float power_area_pdf = emission * pi / total_radiant_power;
    const float uniform_area_pdf = 1.0f / (emitter_count * emitter_area);
    const float area_pdf = (1 - p_uniform) * power_area_pdf + p_uniform * uniform_area_pdf;
    EXPECT_NEAR(nee_pdf, area_pdf * distance_to_emitter * distance_to_emitter, 1e-6f);
}

TEST(ComputeNeePdfTest, EnvironmentShareIsTakenOnlyFromThePowerShare)
{
    constexpr float emission = 0.5f;
    constexpr float total_radiant_power = 10.0f;
    constexpr int emitter_count = 2;
    constexpr float emitter_area = 4.0f;
    constexpr float p_uniform = 0.2f;
    constexpr float p_env_map = 0.3f;

    const RenderInfoView info = neeBudget(total_radiant_power, emitter_count, p_uniform, p_env_map);
    const float nee_pdf = computeNeePdf(
        {0, 0, 0}, {0, 0, 1}, {0, 0, -1}, emissiveMaterial(emission), info, emitter_area);

    const float area_pdf = (1 - p_uniform - p_env_map) * (emission * pi / total_radiant_power)
                         + p_uniform / (emitter_count * emitter_area);
    EXPECT_NEAR(nee_pdf, area_pdf, 1e-6f);
}

TEST(ComputeNeePdfTest, EmitterFreeSceneGivesZeroRatherThanNaN)
{
    const RenderInfoView info = neeBudget(/*total_radiant_power=*/0.0f, /*emitter_count=*/0, /*p_uniform=*/0.0f);

    const float nee_pdf = computeNeePdf({0, 0, 0}, {0, 0, 1}, {0, 0, -1}, emissiveMaterial(0.0f), info, 0.0f);

    EXPECT_EQ(nee_pdf, 0.0f);
}

// --- evaluateDirectLighting ---

TEST(DirectLightingTest, UnoccludedMatchesRenderingEquation)
{
    const Vec3 surfacePos{0, 0, 0};
    const Vec3 surfaceNormal{0, 0, 1};
    const Vec4 reflectance{0.8f, 0.8f, 0.8f, 0};
    const Vec4 emission{1, 1, 1, 0};
    const LightSample light{.p = {0, 0, 2}, .n = {0, 0, -1}, .mat = 0, .pdf = 0.5f};

    const auto result = evaluateDirectLighting(
        surfacePos, surfaceNormal, reflectance, light, emission,
        std::span<const TriangleMeshView>{});

    const float brdf = 0.8f / pi;
    const float geometric = 1.0f * 1.0f / 4.0f;
    const float expected = 1.0f * brdf * geometric / light.pdf;
    test::expectVec4Near(result, {expected, expected, expected, 0}, 1e-6f);
}

TEST(DirectLightingTest, BackFacingSurfaceContributesNothing)
{
    const LightSample light{.p = {0, 0, 2}, .n = {0, 0, -1}, .mat = 0, .pdf = 0.5f};

    const auto result = evaluateDirectLighting(
        {0, 0, 0}, {0, 0, -1}, {0.8f, 0.8f, 0.8f, 0}, light, {1, 1, 1, 0},
        std::span<const TriangleMeshView>{});

    test::expectVec4Near(result, {0, 0, 0, 0});
}

TEST(DirectLightingTest, OccluderBlocksContribution)
{
    HostObject occluder = makeHostObject(test::flatTriangleAtZ(1.0f));
    const std::array<TriangleMeshView, 1> objects{occluder.hostView()};

    const LightSample light{.p = {0, 0, 2}, .n = {0, 0, -1}, .mat = 0, .pdf = 0.5f};

    const auto result = evaluateDirectLighting(
        {0, 0, 0}, {0, 0, 1}, {0.8f, 0.8f, 0.8f, 0}, light, {1, 1, 1, 0},
        objects);

    test::expectVec4Near(result, {0, 0, 0, 0});
}

// --- samplePointOnLights ---

TEST(SamplePointOnLightsTest, SamplesLieOnEmitterWithCorrectPdf)
{
    constexpr float half = 1.0f;
    constexpr float totalArea = (2 * half) * (2 * half);

    HostObject light = makeHostObject(test::squareMeshXY(half), /*withTriangleSampler=*/true);
    const std::array<TriangleMeshView, 1> objects{light.hostView()};

    const std::vector<Material> materials{emissiveMaterial(1.0f)};
    const std::vector<int> emitters{0};
    const RenderInfoView info = neeBudget(emitterPower(totalArea, 1.0f), 1, /*p_uniform=*/0.0f, 0.0f, emitters.data());

    const AliasTable objectTable = generateAliasTable(std::vector<float>{1.0f});
    const AliasTableView lightTable = objectTable.hostView();

    DeterministicRng rng;
    for (int i = 0; i < 2000; ++i)
    {
        const auto sample = samplePointOnLights(
            std::span<const TriangleMeshView>{objects}, std::span<const Material>{materials}, lightTable, info, rng);

        EXPECT_NEAR(sample.p.z, 0.0f, 1e-5f);
        EXPECT_LE(std::abs(sample.p.x), half + 1e-5f);
        EXPECT_LE(std::abs(sample.p.y), half + 1e-5f);
        EXPECT_NEAR(std::abs(sample.n.z), 1.0f, 1e-5f);
        EXPECT_NEAR(sample.pdf, 1.0f / totalArea, 1e-5f);
        EXPECT_EQ(sample.mat, light.material);
    }
}

TEST(SamplePointOnLightsTest, ScaledAndTranslatedEmitterIsSampledInWorldSpace)
{
    constexpr float model_half = 1.0f;
    constexpr float uniform_scale = 3.0f;
    const Vec3 translation{10, 0, 0};

    constexpr float world_half = model_half * uniform_scale;
    constexpr float world_area = (2 * world_half) * (2 * world_half);

    HostObject light = makeHostObject(test::squareMeshXY(model_half), /*withTriangleSampler=*/true);
    light.transform = Transform{.s = {uniform_scale, uniform_scale, uniform_scale}, .p = translation};
    const std::array<TriangleMeshView, 1> objects{light.hostView()};

    const std::vector<Material> materials{emissiveMaterial(1.0f)};
    const std::vector<int> emitters{0};
    const RenderInfoView info = neeBudget(emitterPower(world_area, 1.0f), 1, /*p_uniform=*/0.0f, 0.0f, emitters.data());

    const AliasTable objectTable = generateAliasTable(std::vector<float>{1.0f});
    const AliasTableView lightTable = objectTable.hostView();

    DeterministicRng rng;
    for (int i = 0; i < 2000; ++i)
    {
        const auto drawn = samplePointOnLights(
            std::span<const TriangleMeshView>{objects}, std::span<const Material>{materials}, lightTable, info, rng);

        EXPECT_LE(std::abs(drawn.p.x - translation.x), world_half + 1e-4f);
        EXPECT_LE(std::abs(drawn.p.y - translation.y), world_half + 1e-4f);
        EXPECT_NEAR(drawn.p.z, translation.z, 1e-4f);
        EXPECT_NEAR(drawn.pdf, 1.0f / world_area, 1e-5f);
    }
}

TEST(SamplePointOnLightsTest, SingleEmitterPdfDoesNotDependOnTheUniformShare)
{
    constexpr float area = 4.0f;

    HostObject light = makeHostObject(test::squareMeshXY(1.0f), /*withTriangleSampler=*/true);
    const std::array<TriangleMeshView, 1> objects{light.hostView()};
    const std::vector<Material> materials{emissiveMaterial(1.0f)};
    const std::vector<int> emitters{0};
    const AliasTable objectTable = generateAliasTable(std::vector<float>{1.0f});

    for (const float p_uniform : uniform_shares)
    {
        SCOPED_TRACE(::testing::Message() << "p_uniform = " << p_uniform);
        const RenderInfoView info = neeBudget(emitterPower(area, 1.0f), 1, p_uniform, 0.0f, emitters.data());

        DeterministicRng rng;
        for (int i = 0; i < 200; ++i)
        {
            const auto drawn = samplePointOnLights(
                std::span<const TriangleMeshView>{objects}, std::span<const Material>{materials},
                objectTable.hostView(), info, rng);
            ASSERT_NEAR(drawn.pdf, 1.0f / area, 1e-5f);
        }
    }
}

// The NEE estimate divides by the pdf samplePointOnLights reports, while MIS on a BSDF hit uses
// computeNeePdf for the same point. Both must be the same density, or the two halves of MIS
// do not sum to one.
TEST(SamplePointOnLightsTest, ReportedPdfMatchesComputeNeePdfAtTheSampledPoint)
{
    const TwoEmitterScene scene;
    const Vec3 shading_point{2, 1, -3};

    for (const float p_uniform : uniform_shares)
    {
        SCOPED_TRACE(::testing::Message() << "p_uniform = " << p_uniform);
        const RenderInfoView info = scene.budget(p_uniform);

        DeterministicRng rng;
        for (int i = 0; i < 2000; ++i)
        {
            const auto drawn = scene.draw(info, rng);
            const auto &object = scene.objects[drawn.mat];

            const float sampled_solid_angle_pdf = drawn.pdf * areaToSolidAngle(shading_point, drawn.p, drawn.n);
            const float hit_solid_angle_pdf = computeNeePdf(
                shading_point, drawn.p, drawn.n, scene.materials[drawn.mat], info, object.surface_area);

            ASSERT_GT(hit_solid_angle_pdf, 0.0f);
            ASSERT_NEAR(sampled_solid_angle_pdf / hit_solid_angle_pdf, 1.0f, 1e-4f) << "object " << drawn.mat;
        }
    }
}

TEST(SamplePointOnLightsTest, SelectionFrequencyFollowsTheUniformAndPowerMixture)
{
    const TwoEmitterScene scene;
    constexpr int sample_count = 200000;

    for (const float p_uniform : uniform_shares)
    {
        SCOPED_TRACE(::testing::Message() << "p_uniform = " << p_uniform);
        const RenderInfoView info = scene.budget(p_uniform);

        std::array<int, 3> picks{};
        DeterministicRng rng;
        for (int i = 0; i < sample_count; ++i)
            ++picks[scene.draw(info, rng).mat];

        EXPECT_EQ(picks[TwoEmitterScene::dark_object], 0);
        for (const int object : {TwoEmitterScene::big_light, TwoEmitterScene::small_light})
        {
            const double frequency = static_cast<double>(picks[object]) / sample_count;
            EXPECT_NEAR(frequency, scene.selectionProbability(object, p_uniform), 5e-3) << "object " << object;
        }
    }
}

// E[1{object k} / pdf] = area of k exactly when the reported pdf is the density the sampler
// actually draws from, so this ties the pdf to the real selection frequencies.
TEST(SamplePointOnLightsTest, InversePdfIntegratesToEachEmittersArea)
{
    const TwoEmitterScene scene;
    constexpr int sample_count = 200000;

    for (const float p_uniform : uniform_shares)
    {
        SCOPED_TRACE(::testing::Message() << "p_uniform = " << p_uniform);
        const RenderInfoView info = scene.budget(p_uniform);

        std::array<double, 3> area_estimate{};
        DeterministicRng rng;
        for (int i = 0; i < sample_count; ++i)
        {
            const auto drawn = scene.draw(info, rng);
            area_estimate[drawn.mat] += 1.0 / drawn.pdf / sample_count;
        }

        EXPECT_NEAR(area_estimate[TwoEmitterScene::big_light], TwoEmitterScene::big_area, 0.01 * TwoEmitterScene::big_area);
        EXPECT_NEAR(area_estimate[TwoEmitterScene::small_light], TwoEmitterScene::small_area, 0.01 * TwoEmitterScene::small_area);
    }
}

// The direct-lighting estimate is what ends up in the image: changing the budget may change the
// noise but not the mean.
TEST(SamplePointOnLightsTest, DirectLightingEstimateDoesNotDependOnTheUniformShare)
{
    const TwoEmitterScene scene;
    constexpr int sample_count = 400000;
    const Vec3 surface_pos{2, 1, -3};
    const Vec3 surface_normal{0, 0, 1};
    const Vec4 reflectance{1, 1, 1, 0};

    const auto estimate = [&](float p_uniform) {
        const RenderInfoView info = scene.budget(p_uniform);
        DeterministicRng rng;
        double sum = 0.0;
        for (int i = 0; i < sample_count; ++i)
        {
            const auto drawn = scene.draw(info, rng);
            const auto *light = std::get_if<DiffuseMaterial>(&scene.materials[drawn.mat]);
            sum += evaluateDirectLighting(
                surface_pos, surface_normal, reflectance, drawn, light->emission,
                std::span<const TriangleMeshView>{scene.objects}).x;
        }
        return sum / sample_count;
    };

    const double power_only = estimate(0.0f);
    ASSERT_GT(power_only, 0.0);
    for (const float p_uniform : {0.25f, 0.75f, 1.0f})
        EXPECT_NEAR(estimate(p_uniform), power_only, 0.01 * power_only) << "p_uniform = " << p_uniform;
}

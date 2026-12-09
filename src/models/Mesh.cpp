#include "models/Mesh.hpp"

#include "Log.hpp"
#include "Utils.hpp"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
    constexpr bool isBlank(char c)
    {
        return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f';
    }

    class TokenReader
    {
    public:
        explicit TokenReader(std::string_view text) : rest(text) {}

        std::string_view next()
        {
            skipBlanks();

            size_t length = 0;
            while (length < rest.size() && !isBlank(rest[length])) ++length;

            const auto token = rest.substr(0, length);
            rest.remove_prefix(length);
            return token;
        }

    private:
        void skipBlanks()
        {
            size_t count = 0;
            while (count < rest.size() && isBlank(rest[count])) ++count;
            rest.remove_prefix(count);
        }

        std::string_view rest;
    };

    template<typename T>
    bool parseWholeToken(std::string_view token, T &value)
    {
        const auto end = token.data() + token.size();
        const auto [ptr, ec] = std::from_chars(token.data(), end, value);
        return ec == std::errc{} && ptr == end;
    }

    float parseCoordinate(std::string_view token)
    {
        if (token.starts_with('+')) token.remove_prefix(1);

        float value = 0;
        if (token.empty() || !parseWholeToken(token, value))
        {
            throw std::runtime_error(std::format("Failed to parse coordinate: '{}'", token));
        }

        return value;
    }

    Vec3 parseVec3(TokenReader &tokens)
    {
        const float x = parseCoordinate(tokens.next());
        const float y = parseCoordinate(tokens.next());
        const float z = parseCoordinate(tokens.next());
        return Vec3{x, y, z};
    }

    int32_t parseIndex(std::string_view token, size_t defined_count)
    {
        int32_t index = 0;
        if (!parseWholeToken(token, index))
        {
            throw std::runtime_error(std::format("Failed to parse index: '{}'", token));
        }

        const bool is_relative = index < 0;
        return is_relative ? static_cast<int32_t>(defined_count) + index : index - 1;
    }

    Vertex parseFaceVertex(std::string_view token, const Mesh &mesh)
    {
        constexpr size_t max_fields = 3;
        std::array<std::string_view, max_fields> fields{};
        size_t field_count = 0;

        while (true)
        {
            if (field_count == max_fields)
            {
                throw std::runtime_error(std::format("Too many indices in face vertex: '{}'", token));
            }

            const auto slash = token.find('/');
            fields[field_count++] = token.substr(0, slash);

            if (slash == std::string_view::npos) break;
            token.remove_prefix(slash + 1);
        }

        const auto position_field = fields[0];
        const auto normal_field = fields[2];

        if (position_field.empty())
        {
            throw std::runtime_error("Face vertex is missing its position index");
        }

        constexpr int32_t first_normal = 0;

        return Vertex{
            .pi = parseIndex(position_field, mesh.points.size()),
            .ni = normal_field.empty() ? first_normal : parseIndex(normal_field, mesh.normals.size()),
        };
    }

    void parseFace(TokenReader &tokens, Mesh &mesh)
    {
        constexpr size_t TRIANGLE_SIDES = 3;
        std::array<Vertex, TRIANGLE_SIDES> vertices{};
        size_t side_count = 0;

        for (auto token = tokens.next(); !token.empty(); token = tokens.next())
        {
            const auto vertex = parseFaceVertex(token, mesh);
            if (side_count < TRIANGLE_SIDES) vertices[side_count] = vertex;
            ++side_count;
        }

        if (side_count > TRIANGLE_SIDES)
        {
            throw std::runtime_error(std::format(
                "Triangulation not supported. Found face with {} vertices", side_count
            ));
        }

        if (side_count < TRIANGLE_SIDES) return;

        mesh.triangles.push_back(Triangle{.a = vertices[0], .b = vertices[1], .c = vertices[2]});
    }

    void parseLine(std::string_view line, Mesh &mesh)
    {
        TokenReader tokens(line);
        const auto tag = tokens.next();

        if (tag.empty() || tag.starts_with('#')) return;
        if (tag == "mtllib" || tag == "s" || tag == "vt") return;

        if (tag == "v")
        {
            mesh.points.push_back(parseVec3(tokens));
            return;
        }

        if (tag == "vn")
        {
            mesh.normals.push_back(parseVec3(tokens));
            return;
        }

        if (tag == "o")
        {
            const auto name = tokens.next();
            if (!name.empty()) mesh.name = name;
            return;
        }

        if (tag == "f")
        {
            parseFace(tokens, mesh);
            return;
        }

        throw std::runtime_error(std::format("Unrecognized tag: {}", tag));
    }

    Mesh parseObj(std::string_view text)
    {
        Mesh mesh;
        mesh.name = "Mesh";

        size_t line_number = 0;

        while (!text.empty())
        {
            ++line_number;

            const auto line_end = text.find('\n');
            const auto line = text.substr(0, line_end);
            text.remove_prefix(line_end == std::string_view::npos ? text.size() : line_end + 1);

            try
            {
                parseLine(line, mesh);
            }
            catch (const std::runtime_error &error)
            {
                throw std::runtime_error(std::format("Line {}: {}", line_number, error.what()));
            }
        }

        return mesh;
    }

    std::string readWholeFile(const std::string &fileName)
    {
        std::ifstream in(fileName, std::ios::binary);
        if (!in)
        {
            throw std::runtime_error("Failed to open " + fileName);
        }

        const auto size = std::filesystem::file_size(fileName);
        std::string content(size, '\0');
        in.read(content.data(), static_cast<std::streamsize>(size));

        if (static_cast<size_t>(in.gcount()) != size)
        {
            throw std::runtime_error("Failed to read " + fileName);
        }

        return content;
    }

    void addPlaceholderNormalIfMissing(Mesh &mesh)
    {
        if (mesh.normals.empty())
        {
            mesh.normals.push_back(Vec3{0, 0, 0});
        }
    }

    bool isInRange(int32_t index, size_t count)
    {
        return index >= 0 && static_cast<size_t>(index) < count;
    }

    void validateVertexIndices(const Mesh &mesh)
    {
        for (size_t i = 0; i < mesh.triangles.size(); ++i)
        {
            const Triangle &t = mesh.triangles[i];

            for (const Vertex &v : {t.a, t.b, t.c})
            {
                if (!isInRange(v.pi, mesh.points.size()))
                {
                    throw std::runtime_error(std::format(
                        "Invalid position index on triangle {}: {}. Number of points is {}.",
                        i, v.pi, mesh.points.size()
                    ));
                }

                if (!isInRange(v.ni, mesh.normals.size()))
                {
                    throw std::runtime_error(std::format(
                        "Invalid normal index on triangle {}: {}. Number of normals is {}.",
                        i, v.ni, mesh.normals.size()
                    ));
                }
            }
        }
    }
} // namespace



Mesh loadMesh(const std::string &fileName) {
    if (!std::filesystem::exists(fileName)) {
        throw std::runtime_error("File " + fileName + " does not exist");
    }

    Timer timer;
    Mesh mesh = parseObj(readWholeFile(fileName));

    addPlaceholderNormalIfMissing(mesh);
    validateVertexIndices(mesh);

    logging::debug("Parsed {} in {:.1f} ms", fileName, timer.elapsedSeconds() * 1000);

    return mesh;
}

void normalizeMeshSize(Mesh &mesh)
{
    const auto [center, object_size] = calculateMeshBounds(mesh);

    for (auto &p : mesh.points) {
        p = (p - center) / object_size;
    }
}

void generateCoarseNormals(Mesh &mesh)
{
    std::vector<Vec3> new_normals;

    for (auto &tri : mesh.triangles)
    {
        const auto A = mesh.points[tri.a.pi];
        const auto B = mesh.points[tri.b.pi];
        const auto C = mesh.points[tri.c.pi];

        const auto normal = (A-B).cross(A-C).normalized();

        const auto normal_index = new_normals.size();
        new_normals.push_back(normal);

        tri.a.ni = normal_index;
        tri.b.ni = normal_index;
        tri.c.ni = normal_index;
    }

    mesh.normals = std::move(new_normals);
}

MeshBounds calculateMeshBounds(const Mesh &mesh)
{
    Vec3 sum{};
    for (const auto &p : mesh.points) {
        sum += p;
    }

    const auto center = sum / static_cast<float>(mesh.points.size());

    float object_size = 0;

    for (const auto &p : mesh.points) {
        const auto distance = (p - center).length();

        if (distance > object_size) {
            object_size = distance;
        }
    }

    return MeshBounds{
        .center = center,
        .extent = object_size,
    };
}

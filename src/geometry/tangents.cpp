#include <algorithm>
#include <map>
#include <mikktspace.h>
#include <tuple>

#include "almond/math/geometry/tangents.hpp"
#include "mikk_triangles.hpp"

namespace almond::math::geometry::tangents
{
	namespace
	{
		struct Adapter
		{
			std::span<const Corner> input;
			std::span<Result> output;
			std::span<const std::size_t> faces;
			bool failed{};

			static auto get(const SMikkTSpaceContext* c) noexcept -> Adapter&
			{
				return *static_cast<Adapter*>(c->m_pUserData);
			}
			auto index(int face, int local) noexcept -> std::size_t
			{
				if (face < 0 || static_cast<std::size_t>(face) >= faces.size() || local < 0 || local >= 3)
				{
					failed = true;
					return 0;
				}
				return 3 * faces[static_cast<std::size_t>(face)] + static_cast<std::size_t>(local);
			}
			template <auto Member>
			static void read(const SMikkTSpaceContext* c, float* dest, int face, int local) noexcept
			{
				auto& self = get(c);
				const auto& item = self.input[self.index(face, local)];
				std::ranges::copy(item.*Member, dest);
			}
			static void write(const SMikkTSpaceContext* c, const float* t, const float* b, float s, float v,
			                  tbool positive, int face, int local) noexcept
			{
				auto& self = get(c);
				auto& item = self.output[self.index(face, local)];
				std::copy_n(t, 3, item.tangent.begin());
				std::copy_n(b, 3, item.bitangent.begin());
				item.sign = positive ? 1.f : -1.f;
				item.scale_s = s;
				item.scale_t = v;
				item.source = TangentSource::generated;
			}
			auto run() -> bool
			{
				SMikkTSpaceInterface methods{};
				methods.m_getNumFaces = [](const SMikkTSpaceContext* c) noexcept
				{
					return static_cast<int>(get(c).faces.size());
				};
				methods.m_getNumVerticesOfFace = [](const SMikkTSpaceContext*, int) noexcept
				{
					return 3;
				};
				methods.m_getPosition = read<&Corner::position>;
				methods.m_getNormal = read<&Corner::normal>;
				methods.m_getTexCoord = read<&Corner::uv>;
				methods.m_setTSpace = write;
				SMikkTSpaceContext context{&methods, this};
				return genTangSpaceDefault(&context) && !failed;
			}
		};

		auto collapsed(const Corner& a, const Corner& b, const Corner& c) -> bool
		{
			std::array<double, 3> u{}, v{};
			for (std::size_t i = 0; i < 3; ++i)
			{
				u[i] = double(b.position[i]) - a.position[i];
				v[i] = double(c.position[i]) - a.position[i];
			}
			return u[0] * v[1] == u[1] * v[0] && u[1] * v[2] == u[2] * v[1] && u[2] * v[0] == u[0] * v[2];
		}

		auto checked(const Result& item, const Corner& corner) -> bool
		{
			const auto unit = [&](const auto& v)
			{
				float norm{}, projection{};
				for (std::size_t k = 0; k < 3; ++k)
				{
					norm += v[k] * v[k];
					projection += v[k] * corner.normal[k];
				}
				return std::abs(norm - 1) < 1e-4f && std::abs(projection) < 1e-4f;
			};
			return item.source == TangentSource::generated && unit(item.tangent) && unit(item.bitangent) &&
			       item.scale_s > 0 && item.scale_t > 0 && std::isfinite(item.scale_s) && std::isfinite(item.scale_t);
		}

		// Match MikkTSpace's weld key. A seam with multiple possible frames has no unique donor.
		void inherit(std::span<const Corner> input, std::span<Result> output, std::pmr::memory_resource& memory)
		{
			const auto key = [](const Corner& c)
			{
				return std::tuple{c.position, c.normal, c.uv};
			};
			struct Donor
			{
				const Result* frame{};
				bool ambiguous{};
			};
			std::pmr::map<decltype(key(input[0])), Donor> donors{&memory};
			for (std::size_t i = 0; i < input.size(); ++i)
				if (output[i].source == TangentSource::undefined)
					donors.try_emplace(key(input[i]));
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				if (output[i].source != TangentSource::generated)
					continue;
				auto it = donors.find(key(input[i]));
				if (it == donors.end())
					continue;
				auto& d = it->second;
				if (d.frame && *d.frame != output[i])
					d.ambiguous = true;
				d.frame = &output[i];
			}
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				auto& item = output[i];
				if (item.source != TangentSource::undefined)
					continue;
				const auto d = donors.at(key(input[i]));
				if (!d.frame || d.ambiguous)
					continue;
				auto value = *d.frame;
				value.source = TangentSource::inherited;
				value.collapsed_position = item.collapsed_position;
				value.collapsed_uv = item.collapsed_uv;
				item = value;
			}
		}
	} // namespace

	auto generate(std::span<const Corner> input, DegenerateTangent policy, std::pmr::memory_resource& memory)
		-> std::expected<std::pmr::vector<Result>, TangentError>
	{
		const auto count = corner_count(input.size() / 3);
		if (!count || *count != input.size())
			return std::unexpected(TangentError::invalid_count);
		std::pmr::vector<Result> output(input.size(), &memory);
		std::pmr::vector<std::size_t> faces{&memory};
		faces.reserve(input.size() / 3);
		for (std::size_t i = 0; i < input.size(); i += 3)
		{
			const auto& a = input[i];
			const auto& b = input[i + 1];
			const auto& c = input[i + 2];
			const bool position = collapsed(a, b, c);
			const float area = (b.uv[0] - a.uv[0]) * (c.uv[1] - a.uv[1]) - (b.uv[1] - a.uv[1]) * (c.uv[0] - a.uv[0]);
			if (!std::isfinite(area))
				return std::unexpected(TangentError::non_finite);
			const bool uv = std::abs(area) <= std::numeric_limits<float>::min();
			if (!position && !uv)
			{
				faces.push_back(i / 3);
				continue;
			}
			if (policy == DegenerateTangent::reject)
				return std::unexpected(position ? TangentError::degenerate_position : TangentError::degenerate_uv);
			for (auto& item : std::span{output}.subspan(i, 3))
			{
				item.collapsed_position = position;
				item.collapsed_uv = uv;
			}
		}
		if (faces.empty())
			return output;
		// The native hash grid computes both differences and midpoints in FP32.
		for (const auto& item : input)
			for (float x : item.position)
				if (!(std::abs(x) <= std::numeric_limits<float>::max() / 2))
					return std::unexpected(TangentError::invalid_frame);
		if (faces.size() != input.size() / 3 || !detail::triangle_frames(input, output, memory))
		{
			Adapter adapter{input, output, faces};
			if (!adapter.run())
				return std::unexpected(TangentError::generation_failed);
		}
		for (auto f : faces)
			for (std::size_t i = f * 3; i < f * 3 + 3; ++i)
				if (!checked(output[i], input[i]))
					return std::unexpected(TangentError::invalid_frame);
		if (faces.size() != input.size() / 3)
			inherit(input, output, memory);
		return output;
	}
} // namespace almond::math::geometry::tangents

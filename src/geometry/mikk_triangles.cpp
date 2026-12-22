// Altered C++ adaptation of MikkTSpace, not the original source.
// Triangle-only, default angular threshold. Replaces callbacks, sorting and recursive
// adjacency traversal with contiguous corner data, hashed edges and disjoint sets.
/**
 *  Copyright (C) 2011 by Morten S. Mikkelsen
 *
 *  This software is provided 'as-is', without any express or implied
 *  warranty.  In no event will the authors be held liable for any damages
 *  arising from the use of this software.
 *
 *  Permission is granted to anyone to use this software for any purpose,
 *  including commercial applications, and to alter it and redistribute it
 *  freely, subject to the following restrictions:
 *
 *  1. The origin of this software must not be misrepresented; you must not
 *     claim that you wrote the original software. If you use this software
 *     in a product, an acknowledgment in the product documentation would be
 *     appreciated but is not required.
 *  2. Altered source versions must be plainly marked as such, and must not be
 *     misrepresented as being the original software.
 *  3. This notice may not be removed or altered from any source distribution.
 */

#include <algorithm>
#include <bit>

#include "mikk_triangles.hpp"

namespace almond::math::geometry::tangents::detail
{
	namespace
	{
		using V = std::array<float, 3>;
		using Id = std::uint32_t;
		constexpr Id none = UINT32_MAX;
		constexpr Id paired = Id{1} << 31;

		auto add(V a, V b) -> V
		{
			return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
		}
		auto subtract(V a, V b) -> V
		{
			return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
		}
		auto scale(float s, V v) -> V
		{
			return {s * v[0], s * v[1], s * v[2]};
		}
		auto dot(V a, V b) -> float
		{
			return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		}
		auto normalized(V v) -> V
		{
			constexpr auto epsilon = std::numeric_limits<float>::min();
			if (std::abs(v[0]) > epsilon || std::abs(v[1]) > epsilon || std::abs(v[2]) > epsilon)
				return scale(1.f / std::sqrt(dot(v, v)), v);
			return v;
		}
		auto project(V n, V v) -> V
		{
			return normalized(subtract(v, scale(dot(n, v), n)));
		}
		auto next(Id i) -> Id
		{
			return i % 3 == 2 ? i - 2 : i + 1;
		}
		auto equal(const Corner& a, const Corner& b) -> bool
		{
			return a.position == b.position && a.normal == b.normal && a.uv == b.uv;
		}
		// The weld key is independent of the source vertex index. Both signed zeros compare equal.
		auto hash_corner(const Corner& v) -> Id
		{
			Id h = 0;
			const auto mix = [&](float x)
			{
				h = std::rotl(h, 7) ^ (x == 0 ? 0u : std::bit_cast<Id>(x));
				h *= 0x9e3779b1u;
			};
			for (float x : v.position)
				mix(x);
			for (float x : v.normal)
				mix(x);
			for (float x : v.uv)
				mix(x);
			h ^= h >> 16;
			h *= 0x85ebca6bu;
			return h ^ (h >> 13);
		}
		struct Link
		{
			Id parent, following;
			float angle;
		};
		auto root(std::span<Link> links, Id i) -> Id
		{
			while (links[i].parent != i)
			{
				links[i].parent = links[links[i].parent].parent;
				i = links[i].parent;
			}
			return i;
		}
		void join(std::span<Link> links, Id i, Id j)
		{
			i = root(links, i);
			j = root(links, j);
			links[std::max(i, j)].parent = std::min(i, j);
		}

		// Match only reversed edges. Let the original implementation resolve ambiguous incidence.
		auto adjacent(std::span<const Corner> input, std::span<const Result> output, std::span<Id> edges,
		              std::span<Link> links, Id i, Id hash) -> bool
		{
			const auto j = next(i);
			const auto mask = edges.size() - 1;
			for (std::size_t slot = hash & mask;; slot = (slot + 1) & mask)
			{
				auto& entry = edges[slot];
				if (entry == none)
				{
					entry = i;
					return true;
				}
				const auto a = entry & ~paired, b = next(a);
				if (equal(input[i], input[b]) && equal(input[j], input[a]))
				{
					if (entry & paired)
						return false;
					entry |= paired;
					if (output[i].sign == output[b].sign)
					{
						join(links, i, b);
						join(links, j, a);
					}
					return true;
				}
				if (equal(input[i], input[a]) && equal(input[j], input[b]))
					return false;
			}
		}

		// Preserve the FP32 evaluation order of InitTriInfo and EvalTspace, including double acos.
		auto derivatives(std::span<const Corner> input, std::span<Result> output, std::span<Link> links, Id i) -> bool
		{
			const auto& a = input[i];
			const auto& b = input[i + 1];
			const auto& c = input[i + 2];
			const auto u = b.uv[0] - a.uv[0], v = b.uv[1] - a.uv[1], s = c.uv[0] - a.uv[0], t = c.uv[1] - a.uv[1];
			const float area = u * t - v * s;
			const float sign = area > 0 ? 1.f : -1.f;
			const auto d = subtract(b.position, a.position), e = subtract(c.position, a.position);
			const auto x = subtract(scale(t, d), scale(v, e)), y = add(scale(-s, d), scale(u, e));
			const float lx = std::sqrt(dot(x, x)), ly = std::sqrt(dot(y, y));
			const float sx = lx / std::abs(area), sy = ly / std::abs(area);
			constexpr auto minimum = std::numeric_limits<float>::min();
			if (!(lx > minimum && ly > minimum && sx > minimum && sy > minimum))
				return false;
			const auto tangent = scale(sign / lx, x), bitangent = scale(sign / ly, y);
			for (Id j = i; j < i + 3; ++j)
			{
				const auto n = input[j].normal, p = input[j].position;
				const auto left = project(n, subtract(input[next(next(j))].position, p));
				const auto right = project(n, subtract(input[next(j)].position, p));
				const float cosine = std::clamp(dot(left, right), -1.f, 1.f);
				links[j] = {j, none, static_cast<float>(std::acos(static_cast<double>(cosine)))};
				output[j] = {project(n, tangent), project(n, bitangent), sign, sx, sy, TangentSource::generated};
			}
			return true;
		}

		auto reduce(std::span<Link> links, std::span<Result> output, Id i) -> bool
		{
			Result frame{};
			float sum = 0;
			for (Id j = i; j != none; j = links[j].following)
			{
				const auto& r = output[j];
				// At the default 180 degree threshold, antipodal projections can split a fan.
				for (Id k = links[j].following; k != none; k = links[k].following)
					if (!(dot(r.tangent, output[k].tangent) > -1.f && dot(r.bitangent, output[k].bitangent) > -1.f))
						return false;
				const float w = links[j].angle;
				frame.tangent = add(frame.tangent, scale(w, r.tangent));
				frame.bitangent = add(frame.bitangent, scale(w, r.bitangent));
				frame.scale_s += w * r.scale_s;
				frame.scale_t += w * r.scale_t;
				sum += w;
			}
			if (!(sum > 0))
				return false;
			frame.tangent = normalized(frame.tangent);
			frame.bitangent = normalized(frame.bitangent);
			frame.scale_s /= sum;
			frame.scale_t /= sum;
			frame.sign = output[i].sign;
			frame.source = TangentSource::generated;
			for (Id j = i; j != none; j = links[j].following)
				output[j] = frame;
			return true;
		}
	} // namespace

	auto triangle_frames(std::span<const Corner> input, std::span<Result> output, std::pmr::memory_resource& memory)
		-> bool
	{
		const auto n = input.size();
		if (n == 0 || n % 3 || n >= paired || output.size() < n || n > std::numeric_limits<std::size_t>::max() / 4)
			return false;
		std::pmr::vector<Link> links(n, &memory);
		std::pmr::vector<Id> edges(std::bit_ceil(2 * n), none, &memory);
		for (Id i = 0; i < n; i += 3)
		{
			if (!derivatives(input, output, links, i))
				return false;
			const Id a = hash_corner(input[i]), b = hash_corner(input[i + 1]), c = hash_corner(input[i + 2]);
			if (!adjacent(input, output, edges, links, i, a ^ b) ||
			    !adjacent(input, output, edges, links, i + 1, b ^ c) ||
			    !adjacent(input, output, edges, links, i + 2, c ^ a))
				return false;
		}
		// The smallest corner is the root. Prepending in reverse gives ascending face order.
		for (Id i = static_cast<Id>(n); i-- > 0;)
		{
			const auto first = root(links, i);
			if (i != first)
			{
				links[i].following = links[first].following;
				links[first].following = i;
			}
		}
		for (Id i = 0; i < n; ++i)
			if (links[i].parent == i && !reduce(links, output, i))
				return false;
		return true;
	}
} // namespace almond::math::geometry::tangents::detail

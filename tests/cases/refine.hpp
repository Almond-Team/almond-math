#pragma once
#include <map>

#include "discrete.hpp"
namespace almond::math::tests::cases
{
	inline auto refine(const cases::Surface& s)
	{
		cases::Surface mesh{s.points, {}};
		std::map<topology::Edge, std::size_t> mid;
		auto split = [&](auto a, auto b)
		{
			topology::Edge e{std::min(a, b), std::max(a, b)};
			auto [i, added] = mid.emplace(e, mesh.points.size());
			if (added)
			{
				auto p = s.points[a];
				for (std::size_t j = 0; j < 3; ++j)
					p[j] += s.points[b][j];
				auto norm = std::hypot(p[0], p[1], p[2]);
				for (auto& x : p)
					x /= norm;
				mesh.points.push_back(p);
			}
			return i->second;
		};
		for (auto [a, b, c] : s.faces)
		{
			auto x = split(a, b), y = split(b, c), z = split(c, a);
			mesh.faces.insert(mesh.faces.end(), {{a, x, z}, {b, y, x}, {c, z, y}, {x, y, z}});
		}
		return mesh;
	}
} // namespace almond::math::tests::cases

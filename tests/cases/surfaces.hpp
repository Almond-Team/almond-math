#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace almond::math::tests::cases
{
	struct Surface
	{
		using Vertex = std::array<double, 3>;
		using Face = std::array<std::size_t, 3>;
		std::vector<Vertex> points;
		std::vector<Face> faces;
	};

	inline auto square() -> Surface
	{
		return {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, {{0, 1, 2}, {0, 2, 3}}};
	}
	inline auto plane(std::size_t n) -> Surface
	{
		Surface mesh;
		if (n == 0)
			return mesh;
		auto h = 1.0 / static_cast<double>(n);
		for (std::size_t j = 0; j <= n; ++j)
			for (std::size_t i = 0; i <= n; ++i)
			{
				auto a = mesh.points.size();
				mesh.points.push_back({static_cast<double>(i) * h, static_cast<double>(j) * h, 0});
				if (i < n && j < n)
				{
					mesh.faces.push_back({a, a + 1, a + n + 2});
					mesh.faces.push_back({a, a + n + 2, a + n + 1});
				}
			}
		return mesh;
	}
	inline auto fan() -> Surface
	{
		return {{{0, 0, 0}, {1, -1, 0}, {10, 0, 0}, {1, 1, 0}, {3, 0, 0}},
		        {{0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}}};
	}
	inline auto tetrahedron() -> Surface
	{
		return {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}};
	}
	inline auto sphere() -> Surface
	{
		return {{{1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
		        {{0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}, {1, 0, 5}, {2, 1, 5}, {3, 2, 5}, {0, 3, 5}}};
	}
	inline auto ring() -> Surface
	{
		return {{{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}, {-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}},
		        {{0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}}};
	}
	inline auto torus() -> Surface
	{
		Surface mesh;
		constexpr std::size_t n = 8;
		for (std::size_t i = 0; i < n; ++i)
			for (std::size_t j = 0; j < n; ++j)
			{
				const double u = 2 * std::numbers::pi * static_cast<double>(i) / n,
							 v = 2 * std::numbers::pi * static_cast<double>(j) / n;
				const double r = 2 + std::cos(v);
				mesh.points.push_back({r * std::cos(u), r * std::sin(u), std::sin(v)});
				auto a = i * n + j, b = (i + 1) % n * n + j, c = (i + 1) % n * n + (j + 1) % n, d = i * n + (j + 1) % n;
				mesh.faces.push_back({a, b, c});
				mesh.faces.push_back({a, c, d});
			}
		return mesh;
	}
	inline auto two_disks() -> Surface
	{
		auto m = square();
		const auto next = square();
		for (auto p : next.points)
		{
			p[0] += 2;
			m.points.push_back(p);
		}
		m.faces.push_back({4, 5, 6});
		m.faces.push_back({4, 6, 7});
		return m;
	}
} // namespace almond::math::tests::cases

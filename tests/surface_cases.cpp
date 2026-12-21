#include <algorithm>
#include <map>

#include "cases/surfaces.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace cases;
		bool inspect(const Surface& m, std::size_t edges, std::size_t boundary, double area)
		{
			std::map<std::pair<std::size_t, std::size_t>, int> counts;
			double total = 0;
			for (auto f : m.faces)
			{
				std::array<double, 3> normal{};
				for (std::size_t k = 0; k < 3; ++k)
				{
					auto i = f[k], j = f[(k + 1) % 3];
					if (i >= m.points.size() || j >= m.points.size() || i == j)
						return false;
					counts[std::minmax(i, j)] += i < j ? 1 : -1;
					auto u = (k + 1) % 3, v = (k + 2) % 3;
					auto a = m.points[f[0]], b = m.points[f[1]], c = m.points[f[2]];
					normal[k] = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
				}
				double measure = std::hypot(normal[0], normal[1], normal[2]) / 2;
				if (!(measure > 0) || (boundary && normal[2] <= 0))
					return false;
				total += measure;
			}
			return counts.size() == edges && 3 * m.faces.size() + boundary == 2 * edges &&
			       static_cast<std::size_t>(std::ranges::count_if(counts,
			                                                      [](const auto& entry)
			                                                      {
																	  return std::abs(entry.second) == 1;
																  })) == boundary &&
			       (area == 0 || std::abs(total - area) < 1e-11);
		}
	} // namespace
	auto surface_cases() -> bool
	{
		return inspect(square(), 5, 4, 1) && inspect(plane(4), 56, 16, 1) && inspect(fan(), 8, 4, 10) &&
		       inspect(tetrahedron(), 6, 0, (3 + std::sqrt(3.)) / 2) && inspect(sphere(), 12, 0, 4 * std::sqrt(3.)) &&
		       inspect(ring(), 16, 8, 12) && inspect(torus(), 192, 0, 0) && inspect(two_disks(), 10, 8, 2);
	}
} // namespace almond::math::tests

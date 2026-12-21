#include "almond/math/discrete/mass.hpp"
#include "almond/math/linalg/sparse/spectrum.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool surface_modes()
	{
		using namespace discrete;
		auto get = [](const auto& m, Id count)
		{
			auto h = triangle_stars(m.c, m.x).value();
			return sp::spectrum(h.stiffness(m.c).value(), *sp::Matrix::diagonal(h.weights[0]), {count}).value();
		};
		cases::Mesh s(cases::square()), two(cases::two_disks());
		auto small = get(s, 4), modes = get(two, 4);
		for (Id i = 0; i < 4; ++i)
		{
			if (std::abs(small.values[i] - 3 * double(i)) > 1e-10)
				return false;
			for (Id j = 0; j < 4; ++j)
				if (std::abs(sp::dot(modes.modes[i], *modes.mass.apply(modes.modes[j])) - (i == j)) > 1e-11)
					return false;
		}
		if (!get(two, 1).cuts_cluster || modes.boundaries != std::vector<Id>{0, 2, 4} || modes.cuts_cluster)
			return false;
		sp::Vector x{1, 1, 1, 1, -2, -2, -2, -2};
		auto y = modes.project(x, 0, 2).value();
		for (Id i = 0; i < 8; ++i)
			if (std::abs(x[i] - y[i]) > 1e-10)
				return false;
		auto mesh = cases::two_disks();
		for (auto& f : mesh.faces)
			for (auto& i : f)
				i = 7 - i;
		std::ranges::reverse(mesh.points);
		auto changed = get(cases::Mesh(mesh), 4);
		sp::Vector b{1, 2, 3, 4, 0, 1, 2, 1};
		auto z = modes.project(b, 2, 4).value();
		std::ranges::reverse(b);
		auto zz = changed.project(b, 2, 4).value();
		for (Id i = 0; i < 8; ++i)
			if (std::abs(z[i] - zz[7 - i]) > 1e-10)
				return false;
		cases::Mesh grid(cases::plane(5));
		auto low = get(grid, 4);
		return low.iterations > 1 && low.values[1] > 0 && low.residuals[0] < 1e-9;
	}
} // namespace almond::math::tests

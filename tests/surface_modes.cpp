#include "almond/math/discrete/mass.hpp"
#include "almond/math/linalg/sparse/spectrum.hpp"
#include "almond/math/spectral/surface.hpp"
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
		namespace ss = surface_spectrum;
		ss::Metric metric{two.c.revision(), 1, ss::Mass::lumped};
		auto band = ss::prefix(modes, 3, ss::Cut::expand, metric).value();
		if (band.count != 4 || ss::prefix(modes, 3, ss::Cut::shrink, metric)->count != 2 ||
		    ss::prefix(modes, 3, ss::Cut::reject, metric) ||
		    ss::prefix(get(two, 1), 1, ss::Cut::expand, metric).error() != sp::Error::unavailable)
			return false;
		auto h = triangle_stars(two.c, two.x).value();
		auto extra = ss::prepare(h.stiffness(two.c).value(), modes.mass, {1}, ss::Cut::expand, metric);
		if (!extra || extra->band.count != 2)
			return false;
		auto rotated = modes;
		for (Id k = 0; k < 4; k += 2)
			for (Id i = 0; i < x.size(); ++i)
			{
				rotated.modes[k][i] = .6 * modes.modes[k][i] + .8 * modes.modes[k + 1][i];
				rotated.modes[k + 1][i] = .8 * modes.modes[k][i] - .6 * modes.modes[k + 1][i];
			}
		auto filter = ss::Filter::heat(modes, band, .3).value();
		auto filtered = filter.apply(modes, metric, x).value();
		auto stale = metric;
		stale.geometry++;
		if (filter.apply(modes, stale, x) || ss::hks(modes, band, metric, 0) ||
		    ss::error(modes, filtered, x).value() > 1e-10)
			return false;
		auto a1 = ss::hks(modes, band, metric, .3).value(), a2 = ss::hks(rotated, band, metric, .3).value();
		auto attenuated = filter.apply(rotated, metric, modes.modes[2]).value();
		for (Id i = 0; i < x.size(); i++)
			if (std::abs(a1.values[i] - a2.values[i]) > 1e-11 ||
			    std::abs(attenuated[i] - std::exp(-.3 * modes.values[2]) * modes.modes[2][i]) > 1e-10)
				return false;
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
		auto proj = ss::Filter::make(modes, ss::prefix(modes, 3, ss::Cut::shrink, metric).value(),
		                             [](double)
		                             {
										 return 1.;
									 })
		                .value();
		if (ss::error(modes, proj.apply(rotated, metric, b).value(), modes.project(b, 0, 2).value()).value() > 1.e-10)
			return false;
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

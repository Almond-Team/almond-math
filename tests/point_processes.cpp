#include <complex>

#include "almond/math/stochastic/mass_transition.hpp"
#include "almond/math/stochastic/power.hpp"
#include "cases/blue_tile.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto point_processes() -> bool
	{
		namespace st = stochastic;
		using linalg::make_vec;
		const st::Box torus{1, 1, st::Edge::periodic}, open{1, 1, st::Edge::open};
		if (!st::poisson(torus, 0, {1, 1})->empty() || st::poisson(torus, -1, {1, 1}))
			return false;
		// 16 x 4096 independent realizations. Compare five centered moments at 6 standard errors.
		double sx = 0, sy = 0, xx = 0, xy = 0, yy = 0;
		constexpr unsigned n = 65536;
		for (unsigned i = 0; i < n; i++)
		{
			auto p = st::poisson(open, 8, {123456789, i}).value();
			double a = double(st::window_count(p, make_vec(0., 0.), make_vec(.5, 1.)).value()) - 4;
			double b = double(p.size()) - a - 8;
			sx += a;
			sy += b;
			xx += a * a;
			xy += a * b;
			yy += b * b;
		}
		if (std::max(std::abs(sx), std::abs(sy)) > 12 * 256 ||
		    std::max(std::abs(xx - 4 * n), std::abs(yy - 4 * n)) > 36 * 256 || std::abs(xy) > 24 * 256)
			return false;
		st::Points seam{make_vec(.01, .5), make_vec(.99, .5)};
		if (!st::disk(torus, seam, .1, 2, 2)->exhausted || st::disk(open, seam, .1, 2, 2)->exhausted)
			return false;
		auto a = st::pairs(torus, seam, .1).value();
		if (std::abs(a.nearest[0] - .02) > 1e-14 || a.ripley_k != 1)
			return false;
		seam[1] = make_vec(.26, .5);
		if (std::abs(st::pairs(open, seam, .3)->ripley_k - 4. / 3) > 1.e-14)
			return false;
		for (auto box : {torus, open})
		{
			auto candidates = st::fixed_count(box, 4096, {123456789, 2}).value();
			auto sample = st::disk(box, candidates, .08, 128, 1000).value();
			auto check = st::exclude<st::Point>(
							 candidates,
							 [&](auto x, auto y)
							 {
								 return box.distance(x, y);
							 },
							 .08, 128, 1000)
			                 .value();
			if (sample.points.size() != check.size())
				return false;
			for (std::size_t j = 0; j < check.size(); j++)
				if (box.distance(candidates[check[j]], sample.points[j]) != 0)
					return false;
			if (st::pairs(box, sample.points, .079999)->pairs)
				return false;
		}
		// Points one unit either side of a fold at a right angle.
		std::array<double, 2> unfolded{-1, 1};
		if (st::exclude<double>(
				unfolded,
				[](double u, double v)
				{
					return std::hypot(u, v);
				},
				1.6, 2, 2)
		            ->size() != 1 ||
		    st::exclude<double>(
				unfolded,
				[](double u, double v)
				{
					return std::abs(u - v);
				},
				1.6, 2, 2)
		            ->size() != 2)
			return false;
		st::Points lattice, blue;
		auto tile = cases::blue_tile();
		for (unsigned i = 0; i < 256; i++)
		{
			auto x = make_vec((double(i % 16) + .5) / 16, (double(i / 16) + .5) / 16);
			if (tile[i] < 64)
				blue.push_back(x);
			if (i % 2 == 0 && (i / 16) % 2 == 0)
				lattice.push_back(x);
		}
		auto power = st::power(torus, lattice, 16, st::Taper::box).value();
		for (unsigned k = 1; k < 256; k++)
		{
			std::complex<double> f{};
			for (auto& p : lattice)
				f += std::polar(1., -2 * std::numbers::pi * (double(k % 16) * p[0] + double(k / 16) * p[1]));
			if (std::abs(power.grid[k] - std::norm(f) / 64) > 1e-11)
				return false;
		}
		if (power.grid[0] != 0 || std::abs(power.grid[8] - 64) > 1e-10 ||
		    st::power(torus, blue, 16, st::Taper::hann)->grid[0] != 0)
			return false;
		auto c = topology::Complex::surface(3, std::array<topology::Face, 1>{{{0, 1, 2}}}).value();
		std::array vertices{make_vec(0., 0., 0.), make_vec(1., 0., 0.), make_vec(0., 1., 0.)};
		auto mass = discrete::whitney::mass(c, vertices, 0).value();
		auto chain = st::mass_transition(mass).value();
		auto row = chain.transition.row(0);
		if (std::abs(row[0] - .5) > 1.e-14 || std::abs(row[1] - .25) > 1.e-14 || std::abs(row[2] - .25) > 1.e-14 ||
		    !chain.transition.detailed_balance(chain.invariant).value())
			return false;
		auto next = chain.transition.propagate(chain.invariant).value();
		for (unsigned j = 0; j < 3; j++)
			if (std::abs(next[j] - 1. / 3) > 1.e-14)
				return false;
		for (double v : {0., -1.})
			if (st::mass_transition(discrete::sp::Matrix::diagonal(std::array{1., v}).value()))
				return false;
		return true;
	}
} // namespace almond::math::tests

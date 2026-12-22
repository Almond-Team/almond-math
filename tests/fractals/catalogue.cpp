#include <complex>

#include "almond/math/fractals/chain.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_catalogue() -> bool
	{
		using namespace fractals::flame;
		using enum Kind;
		using V = Variation<double>;
		using C = std::complex<double>;
		constexpr double pi = std::numbers::pi;
		const auto xy = [](double x, double y)
		{
			return linalg::make_vec(x, y);
		};
		constexpr Draws words{0x80000001u, 0x40000000u, 0x40000000u, 0x40000000u, 0x40000000u};
		const double r = .25 + 0x1p-24, phase = 2 * pi * (.5 + 0x1p-24);
		const C circle{std::cos(phase), std::sin(phase)};
		const std::array<V, 15> variations{V{waves, 1, {2, 3, 1, 1}},
		                                   V{fisheye},
		                                   V{popcorn, 1, {1, 2}},
		                                   V{julia},
		                                   V{julian, 1, {2, 1}},
		                                   V{julia_scope, 1, {2, 1}},
		                                   V{mobius, 1, {1, 0, 1, 0, 0, 0, 1, 0}},
		                                   V{blur},
		                                   V{gaussian_blur},
		                                   V{noise},
		                                   V{curl, 1, {1, 0}},
		                                   V{fan, 1, {1, 0}},
		                                   V{rings, 1, {.5}},
		                                   V{blob, 1, {1, 2, 1}},
		                                   V{pdj, 1, {1, 1, 1, 1}}};
		const std::array<C, 15> regular{C{2 * std::sin(1.), 1.},
		                                1.,
		                                std::sin(std::tan(3.)) + C{0, 1},
		                                -1.,
		                                std::polar(1., 5 * pi / 4),
		                                std::polar(1., 3 * pi / 4),
		                                C{1, 1},
		                                circle * r,
		                                circle * (4 * r - 2),
		                                C{0, circle.imag() * r},
		                                C{.5, .5},
		                                C{0, 1},
		                                .75,
		                                C{0, 1.5},
		                                C{std::sin(1.) - 1, -std::cos(1.)}};
		const std::array<C, 15> zero{0., 0., 0., 0., 0., 0.,       1., circle * r, circle * (4 * r - 2),
		                             0., 0., 0., 0., 0., C{-1, -1}};
		for (unsigned i = 0; i < variations.size(); ++i)
		{
			if (unsigned(variations[i].kind) != i + 12 || traits(variations[i].kind).weight_inside)
				return false;
			for (unsigned j = 0; j < 2; ++j)
			{
				auto v = vary(variations[i], xy(0, j), words);
				if (!v || std::abs(C{(*v)[0], (*v)[1]} - (j ? regular : zero)[i]) > 1e-12)
					return false;
			}
		}
		const auto x = linalg::make_vec(2., 0., 0.);
		const V inv{inversion, 1, {1}}, refl{reflection, 1, {1, 0, 0, 1}};
		const auto q = linalg::make_vec(0., 1., 0., 0.);
		auto square = vary(V{quaternion}, q);
		if (!square || (*square)[0] != -1 || (*vary(V{quaternion}, q - q))[0] != 0 ||
		    vary(inv, x - x).error() != NumericError::singular || (*vary(inv, x))[0] != .5 ||
		    (*vary(refl, x))[0] != 0 || (*vary(refl, x / 2.))[0] != 1 || V{reflection}.valid(3) || V{julian}.valid(2) ||
		    V{fan}.valid(2) || V{rings}.valid(2) || V{waves}.valid(2) ||
		    vary(V{mobius}, xy(1, 1)).error() != NumericError::singular ||
		    vary(V{curl, 1, {1}}, xy(-1, 0)).error() != NumericError::singular)
			return false;
		Map<double, 2> map;
		map.variations = {{spherical}};
		Chain<double, 2> a{}, b{};
		const auto draws = [&](size_t, unsigned)
		{
			return words;
		};
		using P = geometry::Point<double, void, 2>;
		if (evolve(a, map, 0, draws) || !a.stopped || a.rejected != 1 ||
		    evolve(b, map, 0, draws, FailurePolicy::restart, {P{xy(2, 0)}}) || b.stopped || b.previous ||
		    b.rejected != 1)
			return false;
		return evolve(b, map, 0, draws) && b.point.position.coordinates()[0] == .5 && b.next == 2;
	}
} // namespace almond::math::tests

#include "almond/math/sampling/rotations.hpp"
#include "almond/math/sampling/simplex.hpp"
#include "almond/math/sampling/sobol.hpp"
#include "sampling_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <std::size_t N>
		struct MomentCheck
		{
			std::array<double, N> sums{};
			std::array<std::array<double, N>, N> squares{};
			void add(const auto& x)
			{
				for (std::size_t i = 0; i < N; ++i)
				{
					sums[i] += x[i];
					for (std::size_t j = 0; j < N; ++j)
						squares[i][j] += x[i] * x[j];
				}
			}
			bool check(unsigned n, bool bary) const
			{
				for (std::size_t i = 0; i < N; ++i)
				{
					if (std::abs(sums[i] / n - (bary ? 1. / N : 0)) > .001)
						return false;
					for (std::size_t j = 0; j < N; ++j)
					{
						const double expected = bary ? (i == j ? 2. : 1.) / (N * (N + 1)) : (i == j ? 1. / N : 0.);
						if (std::abs(squares[i][j] / n - expected) > .001)
							return false;
					}
				}
				return true;
			}
		};
	} // namespace
	auto simplex_draws() -> bool
	{
		using namespace sampling;
		using P = geometry::Point<double>;
		using Face = geometry::Simplex<2, double>;
		using Cell = geometry::Simplex<3, double>;
		const P a{}, b{linalg::make_vec(1., 0., 0.)}, c{linalg::make_vec(0., 1., 0.)}, d{linalg::make_vec(0., 0., 1.)};
		const auto face = Face::make({a, b, c}), flat = Face::make({a, b, b});
		const auto cell = Cell::make({a, b, c, d}), sheet = Cell::make({a, b, c, c});
		if (!face || !cell || !flat || !sheet || triangle({}, *flat, 0, 0) || tetrahedron({}, *sheet, 0, 0, 0) ||
		    triangle({}, *face, 1, 0) || haar_so2({}, 1) || haar_so3({}, 0, 0, -1))
			return false;
		const auto t = triangle({}, *face, .25, .5);
		if (!t || t->value.barycentric != std::array{.5, .25, .25} || t->weight.value() != 2 ||
		    t->value.point.coordinates()[0] != .25 || t->value.point.coordinates()[1] != .25)
			return false;
		MomentCheck<3> tri, r3;
		MomentCheck<4> tet;
		MomentCheck<2> r2;
		constexpr unsigned n = 8192;
		for (unsigned i = 0; i < n; ++i)
		{
			auto parameter = [&](unsigned j)
			{
				return (double(*sobol_word(i, j)) + .5) * 0x1p-32;
			};
			const double u = parameter(0), v = parameter(1), w = parameter(2);
			const auto x = triangle({}, *face, u, v);
			const auto y = tetrahedron({}, *cell, u, v, w);
			const auto rot = haar_so2({}, v);
			const auto spin = haar_so3({}, u, v, w);
			if (!x || !y || !rot || !spin || y->weight.value() != 6 || rot->weight.value() != 1 ||
			    spin->weight.value() != 1)
				return false;
			tri.add(x->value.barycentric);
			tet.add(y->value.barycentric);
			const auto p = rot->value.apply(linalg::make_vec(1., 0.));
			const auto q = spin->value.apply(b.coordinates());
			if (std::abs(linalg::length(p) - 1) > 1e-12 || std::abs(linalg::length(q) - 1) > 1e-12)
				return false;
			if (i % 127 == 0)
			{
				const auto opposite = haar_so3({}, u, std::fmod(v + .5, 1.), std::fmod(w + .5, 1.));
				if (!opposite || linalg::length(opposite->value.apply(b.coordinates()) - q) > 1e-12)
					return false;
			}
			r2.add(p);
			r3.add(q);
		}
		return tri.check(n, true) && tet.check(n, true) && r2.check(n, false) && r3.check(n, false);
	}
} // namespace almond::math::tests

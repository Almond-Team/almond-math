#include <complex>

#include "almond/math/fractals/algebraic.hpp"
#include "almond/math/fractals/clifford.hpp"
#include "almond/math/ga/models.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace fractals;
		using namespace numbers;
		template <std::size_t K>
		auto check_components() -> bool
		{
			using V = Multicomplex<double, K>;
			using C = std::complex<double>;
			constexpr size_t n = size_t{1} << K;
			V c{};
			[&]<size_t... I>(std::index_sequence<I...>)
			{
				((mc::component<I>(c) = double(I + 1) / 128), ...);
			}(std::make_index_sequence<n>{});
			auto result = algebraic_orbit(AlgebraicMap<V>{c}, V{}, 5);
			if (result.stop != dynamics::Stop::budget)
				return false;
			// Each extra generator maps independently to +i or -i. Reconstruct by the inverse sign sum.
			std::array<double, n> expected{};
			for (unsigned signs = 0; signs < n / 2; ++signs)
			{
				auto basis = [&](unsigned mask)
				{
					C b{1};
					for (unsigned j = 0; j < K; ++j)
						if (mask & (1u << j))
							b *= C{0, ((signs << 1) & (1u << j)) ? -1. : 1.};
					return b;
				};
				C constant{}, z{};
				for (unsigned j = 0; j < n; ++j)
					constant += basis(j) * (double(j + 1) / 128);
				for (unsigned step = 0; step < 5; ++step)
					z = z * z + constant;
				for (unsigned j = 0; j < n; ++j)
					expected[j] += (std::conj(basis(j)) * z).real() / (n / 2);
			}
			return [&]<size_t... I>(std::index_sequence<I...>)
			{
				return ((std::abs(mc::component<I>(*result.last) - expected[I]) < 1e-12) && ...);
			}(std::make_index_sequence<n>{});
		}
	} // namespace
	auto fractal_extensions() -> bool
	{
		using O = Octonion<double>;
		using Q = linalg::Quat<double>;
		const Q one{1, 0, 0, 0}, i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1};
		const O ell{Q{}, one}, x{one + j};
		const AlgebraicMap<O> left{{}, ProductOrder::two_sided, O{i}, -ell},
			right{{}, ProductOrder::right_grouped, O{i}, -ell};
		const auto y = algebraic_orbit(left, x, 1), z = algebraic_orbit(right, x, 1);
		if (y.last != O{Q{}, 2. * k} || z.last != -*y.last || left.directional(x, x) != 2. * *y.last ||
		    right.directional(x, x) != 2. * *z.last)
			return false;
		using B = BiQuat<double>;
		const B q{one, i}, b{j, k};
		if (algebraic_orbit(AlgebraicMap<B>{b, ProductOrder::left, B{j}}, q, 1).last != B{3. * j, 2. * j * i + k} ||
		    B{j} * (q * q) == (q * q) * B{j})
			return false;
		using Map = CliffordSquare<ga::Ega3<void>, double, 0, 3>;
		using V = Map::Value;
		const Map map{V{{.25, 0}}};
		const V axis{{0, 1}};
		if (map.orbit(axis, 1).last->coefficients() != std::array{-.75, 0.} ||
		    map.directional(axis, axis).coefficients() != std::array{-2., 0.})
			return false;
		return check_components<2>() && check_components<3>();
	}
} // namespace almond::math::tests

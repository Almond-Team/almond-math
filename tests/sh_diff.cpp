#include "cases/sh_diff.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		template <unsigned L>
		auto adjoint() -> bool
		{
			using namespace cases::harmonics;
			Derivatives<L> data;
			std::array<double, data.n> gradient{};
			for (auto d : directions)
			{
				const auto u = *linalg::try_normalize(d.coordinates());
				const auto v = linalg::make_vec(.25, -.5, .75);
				data.tangent = v - scale(u, linalg::dot(u, v));
				const auto diff = sh::Differential<>::make(L, d, data.c).value();
				const auto jvp = diff.jvp(data.tangent, data.dc).value();
				const auto pull = diff.vjp(data.seed, gradient).value();
				double rhs = linalg::dot(pull, data.tangent);
				for (std::size_t i = 0; i < data.n; ++i)
					rhs += gradient[i] * data.dc[i];
				if (std::abs(linalg::dot(pull, u)) > 1e-12 || std::abs(data.seed * jvp - rhs) > 1e-12 ||
				    std::abs(jvp - data.difference(d)) > 1e-8)
					return false;
			}
			return !sh::Differential<>::make(L, D{}, data.c);
		}
	} // namespace
	auto sh_diff() -> bool
	{
		return adjoint<0>() && adjoint<1>() && adjoint<2>() && adjoint<3>() && adjoint<9>();
	}
} // namespace almond::math::tests

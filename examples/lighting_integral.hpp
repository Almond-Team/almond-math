#pragma once

#include "almond/math/monte_carlo/designs.hpp"
#include "almond/math/monte_carlo/mis.hpp"
#include "almond/math/sampling/geometric.hpp"

namespace almond::math::examples
{
	enum class LightingMethod
	{
		mc,
		mis,
		qmc,
		rqmc
	};

	/// Irradiance at +Z under L(w) = 1 + 3 z^4 + x/2. Integral = 2*pi.
	inline auto lighting_integral(LightingMethod method, sampling::Stream stream, unsigned n)
		-> std::expected<double, monte_carlo::Error>
	{
		namespace mc = monte_carlo;
		using namespace probability;
		using G = sampling::Geometric<>;
		if (n == 0 || n % 8 != 0)
			return std::unexpected(mc::Error::invalid_budget);
		constexpr Support sky{18, 1};
		const auto integrand = [](const auto& direction)
		{
			const auto& v = direction.coordinates();
			const double z = v[2], z2 = z * z;
			return (1 + 3 * z2 * z2 + .5 * v[0]) * z;
		};
		const auto uniform = [&](const std::array<double, 2>& uv)
		{
			const auto s = G::hemisphere(sky, uv[0], uv[1]).value();
			return integrand(s.value) / s.weight.value();
		};
		if (method == LightingMethod::mis)
		{
			const mc::FixedCounts<2> counts{n / 2, n / 2};
			double sum = 0;
			for (unsigned i = 0; i < n; ++i)
			{
				const double u = (double(sampling::philox_word(stream, {i})) + .5) * 0x1p-32;
				const double v = (double(sampling::philox_word(stream, {i, 0, 1})) + .5) * 0x1p-32;
				const auto s = (i % 2 ? G::cosine_hemisphere(sky, u, v) : G::hemisphere(sky, u, v)).value();
				using D = Density<Measure::solid_angle>;
				const std::array p{D::make(sky, .5 / std::numbers::pi),
				                   D::make(sky, s.value.coordinates()[2] / std::numbers::pi)};
				auto term = mc::mis_contribution(integrand(s.value), i % 2, p, counts, mc::Heuristic::balance);
				if (!term)
					return std::unexpected(term.error());
				sum += *term;
			}
			return sum;
		}
		const auto estimate = method == LightingMethod::mc  ? mc::iid<2>(stream, n, uniform) :
		                      method == LightingMethod::qmc ? mc::qmc<2>(n, uniform) :
		                                                      mc::rqmc<2>(stream, 8, n / 8, uniform);
		if (!estimate)
			return std::unexpected(estimate.error());
		return estimate->value;
	}
} // namespace almond::math::examples

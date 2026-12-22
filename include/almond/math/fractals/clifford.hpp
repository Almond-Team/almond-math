#pragma once

#include <cmath>

#include "almond/math/dynamics/orbit.hpp"
#include "almond/math/ga/sparse.hpp"

namespace almond::math::fractals
{
	/// Explicit projected recurrence on the named support. The product is formed before projection.
	template <class A, class T, std::size_t... Blades>
	struct CliffordSquare
	{
		using Value = ga::SparseMV<A, T, Blades...>;
		Value c;
		[[nodiscard]] auto operator()(const Value& x) const -> Value
		{
			return ga::project<Blades...>(ga::geometric_product(x, x) + c);
		}
		[[nodiscard]] auto directional(const Value& x, const Value& d) const -> Value
		{
			return ga::project<Blades...>(ga::geometric_product(x, d) + ga::geometric_product(d, x));
		}
		[[nodiscard]] auto orbit(Value z, dynamics::StepIndex limit) const
		{
			auto finite = [](const Value& v)
			{
				return std::ranges::all_of(v.coefficients(),
				                           [](T x)
				                           {
											   return std::isfinite(x);
										   });
			};
			return dynamics::trace(dynamics::Recurrence{[&](Value x, int, auto) -> dynamics::Checked<Value>
			                                            {
															if (!finite(c))
																return std::unexpected(
																	dynamics::Fault::invalid_parameters);
															return x;
														},
			                                            [&](Value x, int, auto)
			                                            {
															return (*this)(x);
														}},
			                       z, 0, limit,
			                       [&](const Value& x, auto) -> dynamics::Criteria
			                       {
									   if (!finite(x))
										   return {false, false, false, dynamics::Fault::nonfinite};
									   return {};
								   });
		}
	};
} // namespace almond::math::fractals

#pragma once

#include <cmath>

#include "almond/math/dynamics/orbit.hpp"
#include "almond/math/numbers/multicomplex.hpp"
#include "almond/math/numbers/octonion.hpp"
#include "almond/math/numbers/quaternion_extensions.hpp"
#include "almond/math/numbers/split_quaternion.hpp"

namespace almond::math::fractals
{
	enum class ProductOrder
	{
		square,
		left,
		sandwich,
		two_sided,
		right_grouped
	};
	template <class N>
	struct AlgebraicMap
	{
		N c{};
		ProductOrder order = ProductOrder::square;
		N a{}, b{};
		[[nodiscard]] constexpr auto operator()(N z) const noexcept -> N
		{
			switch (order)
			{
				case ProductOrder::left:
					return a * (z * z) + c;
				case ProductOrder::sandwich:
					return (z * a) * z + c;
				case ProductOrder::two_sided:
					return (a * (z * z)) * coefficient_traits<N>::conjugate(b) + c;
				case ProductOrder::right_grouped:
					return a * ((z * z) * coefficient_traits<N>::conjugate(b)) + c;
				default:
					return z * z + c;
			}
		}
		[[nodiscard]] constexpr auto directional(N z, N v, N dc = {}) const noexcept -> N
		{
			if (order == ProductOrder::sandwich)
				return (v * a) * z + (z * a) * v + dc;
			if (order == ProductOrder::right_grouped)
				return a * ((v * z + z * v) * coefficient_traits<N>::conjugate(b)) + dc;
			auto d = z * v + v * z;
			if (order == ProductOrder::left)
				return a * d + dc;
			if (order == ProductOrder::two_sided)
				return (a * d) * coefficient_traits<N>::conjugate(b) + dc;
			return d + dc;
		}
	};
	namespace orbit_detail
	{
		template <class T>
		constexpr auto beyond(T magnitude, T c) -> bool
		{
			return magnitude > T{.5} + std::sqrt(T{.25} + c);
		}
		template <class T>
		auto escapes(numbers::Dual<T> z, numbers::Dual<T> c) -> bool
		{
			return beyond(std::abs(z.real), std::abs(c.real));
		}
		template <class T>
		auto escapes(numbers::SplitComplex<T> z, numbers::SplitComplex<T> c) -> bool
		{
			return beyond(std::abs(z.real + z.imaginary), std::abs(c.real + c.imaginary)) ||
			       beyond(std::abs(z.real - z.imaginary), std::abs(c.real - c.imaginary));
		}
		template <class T>
		auto escapes(linalg::Quat<T> z, linalg::Quat<T> c) -> bool
		{
			return beyond(norm(z), norm(c));
		}
		template <class T>
		auto escapes(numbers::Octonion<T> z, numbers::Octonion<T> c) -> bool
		{
			return beyond(norm(z), norm(c));
		}
		template <numbers::mc::Value N>
		auto escapes(N z, N c) -> bool
		{
			using T = numbers::mc::scalar_t<N>;
			using C = numbers::Complex<T>;
			bool escaped = false;
			auto valid = numbers::mc::spectral::apply(z, c,
			                                          [&](C x, C p, std::size_t) -> std::expected<C, NumericError>
			                                          {
														  escaped |= beyond(std::hypot(x.real, x.imaginary),
														                    std::hypot(p.real, p.imaginary));
														  return C{};
													  });
			return valid && escaped;
		}
	} // namespace orbit_detail
	template <class N, class Observer = dynamics::Unobserved>
	[[nodiscard]] auto algebraic_orbit(AlgebraicMap<N> map, N initial, dynamics::StepIndex limit,
	                                   Observer observer = {})
	{
		using namespace dynamics;
		const Recurrence recurrence{[](N z, const AlgebraicMap<N>& p, StepIndex) -> Checked<N>
		                            {
										if (!is_finite(p.c) || !is_finite(p.a) || !is_finite(p.b) ||
										    unsigned(p.order) > unsigned(ProductOrder::right_grouped))
											return std::unexpected(Fault::invalid_parameters);
										return z;
									},
		                            [](N z, const AlgebraicMap<N>& p, StepIndex)
		                            {
										return p(z);
									}};
		return trace(
			recurrence, initial, map, limit,
			[&](N z, StepIndex) -> Criteria
			{
				if (!is_finite(z))
					return {false, false, false, Fault::nonfinite};
				if constexpr (requires { orbit_detail::escapes(z, map.c); })
					if (map.order == ProductOrder::square)
						return {false, orbit_detail::escapes(z, map.c)};
				return {};
			},
			std::move(observer));
	}
} // namespace almond::math::fractals

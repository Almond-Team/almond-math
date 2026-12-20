#pragma once

#include "almond/math/ga/pga3/motor.hpp"
#include "almond/math/geometry/dual_quaternion.hpp"

namespace almond::math::ga::pga3
{
	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto to_dual_quat(const Motor<T, From, To>& motor) noexcept
		-> std::expected<numbers::DualQuat<T>, NumericError>
	{
		return geometry::to_dual_quat(motor.to_rigid());
	}
	template <typename From, typename To = From, almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] auto try_motor(const numbers::DualQuat<T>& value,
	                             T tolerance = T{64} * std::numeric_limits<T>::epsilon()) noexcept
		-> std::expected<Motor<T, From, To>, NumericError>
	{
		auto rigid = geometry::try_rigid<From, To>(value, tolerance);
		if (!rigid)
			return std::unexpected(rigid.error());
		return Motor<T, From, To>::make(*rigid);
	}
} // namespace almond::math::ga::pga3

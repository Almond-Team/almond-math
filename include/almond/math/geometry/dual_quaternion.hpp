#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <span>

#include "almond/math/geometry/affine.hpp"
#include "almond/math/numbers/quaternion_extensions.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto to_dual_quat(const Rigid<T, From, To>& motion) noexcept
		-> std::expected<numbers::DualQuat<T>, NumericError>
	{
		const auto& t = motion.translation.coordinates();
		if (!detail::finite(t))
			return std::unexpected(NumericError::non_finite);
		const auto q = motion.rotation.raw();
		const linalg::Quat<T> half{T{}, t[0] / 2, t[1] / 2, t[2] / 2};
		return numbers::checked_result(numbers::DualQuat<T>{q, half * q});
	}

	/// Raw numbers carry no frame tags. The caller supplies both frames at the boundary.
	template <typename From, typename To = From, detail::SupportedCoefficient T>
	[[nodiscard]] auto try_rigid(const numbers::DualQuat<T>& value,
	                             T tolerance = T{64} * std::numeric_limits<T>::epsilon()) noexcept
		-> std::expected<Rigid<T, From, To>, NumericError>
	{
		if (!numbers::is_finite(value) || !std::isfinite(tolerance))
			return std::unexpected(NumericError::non_finite);
		if (tolerance < 0 || tolerance >= 1)
			return std::unexpected(NumericError::invalid_argument);
		const auto& q = value.real;
		const auto& d = value.imaginary;
		const auto length = linalg::norm(q);
		if (std::abs(length - T{1}) > tolerance)
			return std::unexpected(NumericError::invalid_argument);
		// Check the Study condition relative to the dual part for large translations.
		T scale_d = T{1};
		for (T v : std::span{d.coefficients().coefficients().data(), 4})
			scale_d = std::max(scale_d, std::abs(v));
		if (std::abs(linalg::dot(q.coefficients(), d.coefficients() / scale_d)) > tolerance)
			return std::unexpected(NumericError::invalid_argument);
		const auto unit = linalg::UnitQuat<T, From, To>::from_quat(q);
		if (!unit)
			return std::unexpected(unit.error());
		const auto t = (d * conjugate(unit->raw())).imaginary() * T{2};
		if (!detail::finite(t))
			return std::unexpected(NumericError::out_of_range);
		return Rigid<T, From, To>{*unit, Displacement<T, To>{linalg::make_vec<T, To>(t[0], t[1], t[2])}};
	}
} // namespace almond::math::geometry

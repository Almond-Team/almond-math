#pragma once

#include "almond/math/geometry/affine.hpp"
#include "almond/math/linalg/rotation.hpp"

namespace almond::math::geometry
{
	template <detail::SupportedCoefficient T, typename Frame>
	struct RigidTangent
	{
		linalg::Vec3<T, Frame> angular;
		linalg::Vec3<T, Frame> linear;
	};

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto log_rigid(const Rigid<T, Frame>& pose) noexcept
		-> std::expected<RigidTangent<T, Frame>, NumericError>
	{
		const auto& offset = pose.translation.coordinates();
		if (!detail::finite(offset))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto angular = linalg::log_rotation(pose.rotation);
		const auto theta = linalg::length(angular);
		const auto squared = theta * theta;
		const auto half = theta / T{2};
		const auto coefficient = theta < T{0.1} ? T{1} / T{12} + squared / T{720} + (squared * squared) / T{30240} :
		                                          (T{1} - half / std::tan(half)) / squared;
		const auto cross = linalg::cross(angular, offset);
		const auto linear = offset - scale(cross, T{0.5}) + scale(linalg::cross(angular, cross), coefficient);
		if (!detail::finite(linear))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return RigidTangent<T, Frame>{angular, linear};
	}

	template <detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto exp_rigid(const RigidTangent<T, Frame>& tangent) noexcept
		-> std::expected<Rigid<T, Frame>, NumericError>
	{
		if (!detail::finite(tangent.linear))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto rotation = linalg::exp_rotation(tangent.angular);
		if (!rotation)
		{
			return std::unexpected(rotation.error());
		}
		const auto theta = linalg::length(tangent.angular);
		const auto half = theta / T{2};
		const auto squared = theta * theta;
		const auto a = theta < T{0.1} ? T{0.5} - squared / T{24} + (squared * squared) / T{720} :
		                                T{2} * std::pow(std::sin(half) / theta, T{2});
		const auto b = theta < T{0.1} ? T{1} / T{6} - squared / T{120} + (squared * squared) / T{5040} :
		                                (T{1} - std::sin(theta) / theta) / squared;
		const auto cross = linalg::cross(tangent.angular, tangent.linear);
		const auto offset = tangent.linear + scale(cross, a) + scale(linalg::cross(tangent.angular, cross), b);
		if (!detail::finite(offset))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return Rigid<T, Frame>{*rotation, Displacement<T, Frame>{offset}};
	}

	/// Interpolates start * exp(t log(start^-1 * end)) in the source frame, on the principal branch.
	template <detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto sclerp(const Rigid<T, From, To>& start, const Rigid<T, From, To>& end,
	                          std::type_identity_t<T> parameter) noexcept
		-> std::expected<Rigid<T, From, To>, NumericError>
	{
		if (!detail::finite(start.translation.coordinates()) || !detail::finite(end.translation.coordinates()) ||
		    !std::isfinite(parameter))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (parameter < T{} || parameter > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		if (parameter == T{} || parameter == T{1})
		{
			return parameter == T{} ? start : end;
		}
		const auto relative = compose(inverse(start), end);
		const auto tangent = log_rigid(relative);
		if (!tangent)
		{
			return std::unexpected(tangent.error());
		}
		const auto step =
			exp_rigid(RigidTangent<T, From>{scale(tangent->angular, parameter), scale(tangent->linear, parameter)});
		if (!step)
		{
			return std::unexpected(step.error());
		}
		const auto pose = compose(start, *step);
		if (!detail::finite(pose.translation.coordinates()))
		{
			return std::unexpected(NumericError::out_of_range);
		}
		return pose;
	}
} // namespace almond::math::geometry

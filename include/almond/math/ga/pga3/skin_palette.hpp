#pragma once
#include "almond/math/ga/pga3/dual_quaternion.hpp"
#include "almond/math/geometry/skin_palette.hpp"
namespace almond::math::ga::pga3
{
	template <typename T, typename A, typename B>
	[[nodiscard]] auto skin_bone(const Motor<T, A, B>& motor) noexcept
	{
		return geometry::SkinBone<T, A, B>::make(motor.to_rigid());
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto motor(const geometry::SkinBone<T, A, B>& bone) noexcept
	{
		return try_motor<A, B>(bone.pair());
	}
} // namespace almond::math::ga::pga3

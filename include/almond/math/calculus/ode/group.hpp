#pragma once
#include "almond/math/lie/update.hpp"
namespace almond::math::calculus::ode
{
	template <lie::Side S, class Family, class T, class A, class B>
	auto group_step(const lie::Group<Family, T, A, B>& y,
	                const lie::Tangent<Family, T, lie::UpdateFrame<S, A, B>>& velocity, T h)
	{
		return lie::plus<S>(y, velocity * h);
	}
	template <lie::Side S, class Group, class T, class Field>
	auto group_midpoint(const Group& y, T t, T h, Field&& field) -> std::expected<Group, NumericError>
	{
		auto mid = group_step<S>(y, field(t, y), h / 2);
		if (!mid)
			return std::unexpected(mid.error());
		return group_step<S>(y, field(t + h / 2, *mid), h);
	}
} // namespace almond::math::calculus::ode

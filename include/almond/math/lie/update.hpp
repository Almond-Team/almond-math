#pragma once
#include "almond/math/lie/sim_exp.hpp"
namespace almond::math::lie
{
	enum class Side
	{
		left,
		right
	};
	template <Side S, typename A, typename B>
	using UpdateFrame = std::conditional_t<S == Side::left, B, A>;

	template <Side S, typename F, typename T, typename A, typename B>
	[[nodiscard]] auto plus(const Group<F, T, A, B>& g, const Tangent<F, T, UpdateFrame<S, A, B>>& delta) noexcept
		-> std::expected<Group<F, T, A, B>, NumericError>
	{
		auto step = lie::exp(delta);
		if (!step)
			return std::unexpected(step.error());
		if constexpr (S == Side::left)
			return lie::compose(*step, g);
		else
			return lie::compose(g, *step);
	}
	template <Side S, typename F, typename T, typename A, typename B>
	[[nodiscard]] auto minus(const Group<F, T, A, B>& h, const Group<F, T, A, B>& g) noexcept
		-> std::expected<Tangent<F, T, UpdateFrame<S, A, B>>, NumericError>
	{
		auto inv = lie::inverse(g);
		if (!inv)
			return std::unexpected(inv.error());
		auto logarithm = [](auto value)
		{
			return lie::log(value);
		};
		if constexpr (S == Side::left)
			return lie::compose(h, *inv).and_then(logarithm);
		else
			return lie::compose(*inv, h).and_then(logarithm);
	}
	template <Side From, typename F, typename T, typename A, typename B>
	[[nodiscard]] auto transport(const Group<F, T, A, B>& g,
	                             const Tangent<F, T, UpdateFrame<From, A, B>>& delta) noexcept
	{
		if constexpr (From == Side::right)
			return adjoint(g, delta);
		else
			return lie::inverse(g).and_then(
				[&](auto inverse)
				{
					return adjoint(inverse, delta);
				});
	}
} // namespace almond::math::lie

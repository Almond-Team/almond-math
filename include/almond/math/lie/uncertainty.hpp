#pragma once
#include "almond/math/lie/update.hpp"
namespace almond::math::lie
{
	template <typename F, typename T, typename Frame, Side S, bool Precision>
	struct Uncertainty
	{
		using V = Coordinates<F, Frame>;
		using Matrix =
			std::conditional_t<Precision, linalg::LinearMap<V, dual_t<V>, T>, linalg::LinearMap<dual_t<V>, V, T>>;
		Matrix value;
	};
	template <typename F, typename T, typename Frame, Side S>
	using Covariance = Uncertainty<F, T, Frame, S, false>;
	template <typename F, typename T, typename Frame, Side S>
	using Information = Uncertainty<F, T, Frame, S, true>;

	template <typename F, typename T, typename A, typename B, Side S, bool Precision, typename Frame>
	requires std::same_as<Frame, UpdateFrame<S, A, B>>
	[[nodiscard]] auto transport(const Group<F, T, A, B>& g, const Uncertainty<F, T, Frame, S, Precision>& x) noexcept
		-> std::expected<Uncertainty<F, T, UpdateFrame<S, B, A>, S == Side::left ? Side::right : Side::left, Precision>,
		                 NumericError>
	{
		using Output = Uncertainty<F, T, UpdateFrame<S, B, A>, S == Side::left ? Side::right : Side::left, Precision>;
		if (!detail::finite(x.value))
			return std::unexpected(NumericError::non_finite);
		auto map = [&]
		{
			if constexpr ((S == Side::right) != Precision)
				return adjoint_matrix(g);
			else
				return lie::inverse(g).and_then(
					[](auto inverse)
					{
						return adjoint_matrix(inverse);
					});
		}();
		if (!map)
			return std::unexpected(map.error());
		Output result;
		if constexpr (Precision)
			result.value = linalg::compose(linalg::dual_map(*map), linalg::compose(x.value, *map));
		else
			result.value = linalg::compose(*map, linalg::compose(x.value, linalg::dual_map(*map)));
		if (!detail::finite(result.value))
			return std::unexpected(NumericError::out_of_range);
		return result;
	}
} // namespace almond::math::lie

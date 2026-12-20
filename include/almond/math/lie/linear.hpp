#pragma once
#include "almond/math/lie/group.hpp"
#include "almond/math/linalg/least_squares.hpp"
namespace almond::math::lie
{
	template <std::size_t N, bool Special = false>
	requires(N >= 1)
	struct Linear : group_detail::Dimensions<N, false>
	{
		template <typename A, typename B, typename T>
		static auto valid(const linalg::LinearMap<A, B, T>& m) noexcept -> bool
		{
			auto f = linalg::qr(m);
			if (!f)
				return false;
			auto r = linalg::numerical_rank(*f);
			if (!r || r->count != N)
				return false;
			if constexpr (Special)
				return std::abs(linalg::determinant(m) - 1) <= group_detail::tolerance<T>;
			return true;
		}
	};
	template <std::size_t N, typename T = float, typename A = void, typename B = A>
	using GL = Group<Linear<N>, T, A, B>;
	template <std::size_t N, typename T = float, typename A = void, typename B = A>
	using SL = Group<Linear<N, true>, T, A, B>;
} // namespace almond::math::lie

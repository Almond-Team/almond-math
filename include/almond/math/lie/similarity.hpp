#pragma once
#include "almond/math/lie/motion.hpp"
namespace almond::math::lie
{
	template <std::size_t N>
	requires(N >= 1)
	struct Similarity : group_detail::Dimensions<N, true>
	{
		template <typename A, typename B, typename T>
		static auto scale(const linalg::LinearMap<A, B, T>& m) noexcept -> T
		{
			T maximum{};
			for (std::size_t i = 0; i < N; ++i)
				for (std::size_t j = 0; j < N; ++j)
					maximum = std::max(maximum, std::abs(m(i, j)));
			if (maximum == 0)
				return 0;
			return maximum * (linalg::frobenius_norm(m / maximum) / std::sqrt(static_cast<T>(N)));
		}
		static auto valid(const auto& m) noexcept
		{
			const auto s = scale(m);
			return s > 0 && std::isfinite(s) && group_detail::proper(m / s);
		}
	};
	template <std::size_t N, typename T = float, typename A = void, typename B = A>
	using Sim = Group<Similarity<N>, T, A, B>;
	template <typename T, typename A, typename B>
	[[nodiscard]] auto from_similarity(const geometry::Similarity<T, A, B>& g) noexcept
	{
		return from_affine<Similarity<3>>(geometry::to_affine(g));
	}
	template <std::size_t N, typename T, typename A, typename B>
	[[nodiscard]] auto scale_factor(const Sim<N, T, A, B>& g) noexcept -> T
	{
		return Similarity<N>::scale(g.linear());
	}
	template <typename T, typename A, typename B>
	[[nodiscard]] auto to_similarity(const Sim<3, T, A, B>& g) noexcept
		-> std::expected<geometry::Similarity<T, A, B>, NumericError>
	{
		const auto s = scale_factor(g);
		auto q = linalg::try_rotation(g.linear() / s);
		if (!q)
			return std::unexpected(q.error());
		return geometry::Similarity<T, A, B>::make({*q, geometry::Displacement<T, B>{g.translation()}}, s);
	}
} // namespace almond::math::lie

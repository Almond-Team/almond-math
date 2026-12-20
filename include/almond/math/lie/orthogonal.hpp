#pragma once
#include "almond/math/lie/group.hpp"
#include "almond/math/linalg/metric.hpp"
namespace almond::math::lie
{
	template <std::size_t P, std::size_t Q, bool Special = false>
	requires(P + Q > 0 && P + Q >= P)
	struct Orthogonal : group_detail::Dimensions<P + Q, false>
	{
		template <typename A, typename B, typename T>
		static auto valid(const linalg::LinearMap<A, B, T>& m) noexcept -> bool
		{
			for (std::size_t i = 0; i < P + Q; ++i)
				for (std::size_t j = i; j < P + Q; ++j)
				{
					T product{};
					for (std::size_t k = 0; k < P + Q; ++k)
						product += (k < P ? 1 : -1) * m(k, i) * m(k, j);
					const auto target = i == j ? (i < P ? 1 : -1) : 0;
					if (!(std::abs(product - static_cast<T>(target)) <= group_detail::tolerance<T>))
						return false;
				}
			return !Special || std::abs(linalg::determinant(m) - 1) <= group_detail::tolerance<T>;
		}
	};
	template <std::size_t P, std::size_t Q, typename T = float, typename A = void, typename B = A>
	using O = Group<Orthogonal<P, Q>, T, A, B>;
	template <std::size_t P, std::size_t Q, typename T = float, typename A = void, typename B = A>
	using SOMap = Group<Orthogonal<P, Q, true>, T, A, B>;
	struct Component
	{
		int positive, negative;
		[[nodiscard]] auto connected() const noexcept -> bool
		{
			return positive == 1 && negative == 1;
		}
	};
	template <std::size_t P, std::size_t Q, bool Special, typename T, typename A, typename B>
	[[nodiscard]] auto component(const Group<Orthogonal<P, Q, Special>, T, A, B>& g) noexcept -> Component
	{
		auto sign = [&]<std::size_t N>(std::size_t start)
		{
			if constexpr (N == 0)
				return 1;
			else
			{
				linalg::Mat<N, N, T> block;
				for (std::size_t i = 0; i < N; ++i)
					for (std::size_t j = 0; j < N; ++j)
						block(i, j) = g.matrix()(start + i, start + j);
				return linalg::determinant(block) > 0 ? 1 : -1;
			}
		};
		return {sign.template operator()<P>(0), sign.template operator()<Q>(P)};
	}
	/// G = C^T diag(+I,-I) C, with the eigensolver's ordered basis retained for both directions.
	template <std::size_t P, std::size_t Q, typename T, typename F = void>
	class SignatureBasis
	{
	public:
		using V = VectorSpace<P + Q, F>;
		struct Ordered;
		using W = VectorSpace<P + Q, Ordered>;
		[[nodiscard]] static auto make(const linalg::Metric<V, T>& metric) noexcept
			-> std::expected<SignatureBasis, NumericError>
		{
			if (metric.inertia().positive != P || metric.inertia().negative != Q)
				return std::unexpected(NumericError::degenerate);
			const auto& eigen = metric.spectrum();
			SignatureBasis result;
			for (std::size_t j = 0; j < P + Q; ++j)
			{
				const T scale = std::sqrt(std::abs(eigen.values.at(j)));
				for (std::size_t i = 0; i < P + Q; ++i)
				{
					result.forward_(j, i) = eigen.vectors(i, j) * scale;
					result.backward_(i, j) = eigen.vectors(i, j) / scale;
				}
			}
			return result;
		}
		template <bool Special = false>
		[[nodiscard]] auto import(const linalg::LinearMap<V, V, T>& m) const noexcept
		{
			return Group<Orthogonal<P, Q, Special>, T, Ordered>::from_matrix(
				linalg::compose(forward_, linalg::compose(m, backward_)));
		}
		template <bool Special>
		[[nodiscard]] auto restore(const Group<Orthogonal<P, Q, Special>, T, Ordered>& g) const noexcept
		{
			return linalg::compose(backward_, linalg::compose(g.matrix(), forward_));
		}

	private:
		SignatureBasis() = default;
		linalg::LinearMap<V, W, T> forward_;
		linalg::LinearMap<W, V, T> backward_;
	};
} // namespace almond::math::lie

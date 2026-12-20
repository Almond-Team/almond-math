#pragma once

#include <cmath>
#include <expected>
#include <span>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/matrix_ops.hpp"

namespace almond::math::linalg
{
	/// Active rotation of column vectors. A positive quarter turn maps e_i to e_j.
	template <typename V, detail::SupportedCoefficient T = float>
	requires(detail::is_vector_space<V> && space_traits<V>::dimension >= 2)
	class Givens
	{
	public:
		[[nodiscard]] static auto make(std::size_t i, std::size_t j, T radians) noexcept
			-> std::expected<Givens, NumericError>
		{
			if (i == j || i >= space_traits<V>::dimension || j >= space_traits<V>::dimension)
				return std::unexpected(NumericError::invalid_argument);
			if (!std::isfinite(radians))
				return std::unexpected(NumericError::non_finite);
			return Givens{i, j, std::cos(radians), std::sin(radians)};
		}
		[[nodiscard]] constexpr auto inverse() const noexcept -> Givens
		{
			return {i_, j_, cosine_, -sine_};
		}
		[[nodiscard]] constexpr auto matrix() const noexcept -> LinearMap<V, V, T>
		{
			auto result = identity<V, T>();
			result(i_, i_) = result(j_, j_) = cosine_;
			result(i_, j_) = -sine_;
			result(j_, i_) = sine_;
			return result;
		}
		[[nodiscard]] constexpr auto generator() const noexcept -> LinearMap<V, V, T>
		{
			LinearMap<V, V, T> result;
			result(i_, j_) = -1;
			result(j_, i_) = 1;
			return result;
		}
		[[nodiscard]] constexpr auto apply(Element<V, T> x) const noexcept -> Element<V, T>
		{
			auto& a = x.at({i_});
			auto& b = x.at({j_});
			const T initial = a;
			a = cosine_ * initial - sine_ * b;
			b = sine_ * initial + cosine_ * b;
			return x;
		}
		[[nodiscard]] static constexpr auto compose_sequence(std::span<const Givens> sequence) noexcept
			-> LinearMap<V, V, T>
		{
			auto result = identity<V, T>();
			for (const auto& step : sequence)
				for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
					set_column(result, i, step.apply(column(result, i)));
			return result;
		}

	private:
		constexpr Givens(std::size_t i, std::size_t j, T cosine, T sine) noexcept
			: i_(i), j_(j), cosine_(cosine), sine_(sine)
		{}
		std::size_t i_, j_;
		T cosine_, sine_;
	};
} // namespace almond::math::linalg

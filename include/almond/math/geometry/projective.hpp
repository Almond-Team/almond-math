#pragma once
#include "almond/math/geometry/roles.hpp"
#include "almond/math/spaces/dual.hpp"

namespace almond::math::projective
{
	template <typename F>
	struct WeightFirst {};
	template <std::size_t N, typename F = void>
	using Space = VectorSpace<N + 1, WeightFirst<F>>;
	/// Retain the supplied representative. Normalization is for comparisons and incidence only.
	template <detail::SupportedCoefficient T, typename F, std::size_t N, bool Dual>
	requires(N > 0)
	class Homogeneous
	{
	public:
		using V = Space<N, F>;
		using Value = Element<std::conditional_t<Dual, dual_t<V>, V>, T>;
		static constexpr auto epsilon = 32 * std::numeric_limits<T>::epsilon();
		[[nodiscard]] static auto make(Value coordinates) noexcept -> std::expected<Homogeneous, NumericError>
		{
			if (!detail::finite(coordinates))
				return std::unexpected(NumericError::non_finite);
			T pivot{};
			for (std::size_t i = 0; i <= N; ++i)
				if (std::abs(coordinates.at({i})) > std::abs(pivot))
					pivot = coordinates.at({i});
			if (pivot == 0)
				return std::unexpected(NumericError::degenerate);
			return Homogeneous{coordinates, pivot};
		}
		[[nodiscard]] static auto from_weight_last(linalg::Vec<T, N + 1, F> x) noexcept
		{
			Value v;
			v.at({0}) = x.at({N});
			for (std::size_t i = 0; i < N; ++i)
				v.at({i + 1}) = x.at({i});
			return make(v);
		}
		[[nodiscard]] auto weight_last() const noexcept
		{
			linalg::Vec<T, N + 1, F> v;
			v.at({N}) = value_.at({0});
			for (std::size_t i = 0; i < N; ++i)
				v.at({i}) = value_.at({i + 1});
			return v;
		}
		[[nodiscard]] auto representative() const noexcept -> const Value&
		{
			return value_;
		}
		[[nodiscard]] auto canonical() const noexcept
		{
			return value_ / pivot_;
		}
		[[nodiscard]] auto equivalent(const Homogeneous& other, T tolerance = epsilon) const noexcept -> bool
		{
			const auto x = canonical(), y = other.canonical();
			// Equal magnitudes may choose different pivot axes after rounding.
			T plus{}, minus{};
			for (std::size_t i = 0; i <= N; ++i)
			{
				plus = std::max(plus, std::abs(x.at({i}) + y.at({i})));
				minus = std::max(minus, std::abs(x.at({i}) - y.at({i})));
			}
			return std::min(plus, minus) <= tolerance;
		}
		[[nodiscard]] auto ideal() const noexcept -> bool
		{
			if constexpr (!Dual)
				return value_.at({0}) == 0;
			for (std::size_t i = 1; i <= N; ++i)
				if (value_.at({i}) != 0)
					return false;
			return true;
		}
		[[nodiscard]] auto cartesian(T tolerance = epsilon) const noexcept
			-> std::expected<geometry::Point<T, F, N>, NumericError>
		requires(!Dual)
		{
			if (tolerance < 0 || !std::isfinite(tolerance))
				return std::unexpected(NumericError::invalid_argument);
			if (ideal())
				return std::unexpected(NumericError::at_infinity);
			const auto w = value_.at({0});
			if (tolerance > 0 && std::abs(w / pivot_) <= tolerance)
				return std::unexpected(NumericError::ill_conditioned);
			linalg::Vec<T, N, F> v;
			for (std::size_t i = 0; i < N; ++i)
				v.at({i}) = value_.at({i + 1}) / w;
			if (!detail::finite(v))
				return std::unexpected(NumericError::out_of_range);
			return geometry::Point<T, F, N>{v};
		}

	private:
		Homogeneous(Value value, T pivot) noexcept : value_(value), pivot_(pivot) {}
		Value value_;
		T pivot_;
	};
	template <typename T = float, typename F = void, std::size_t N = 3>
	using Point = Homogeneous<T, F, N, false>;
	template <typename T = float, typename F = void, std::size_t N = 3>
	using Hyperplane = Homogeneous<T, F, N, true>;
} // namespace almond::math::projective

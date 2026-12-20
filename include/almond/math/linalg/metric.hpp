#pragma once

#include <expected>

#include "almond/math/linalg/symmetric_eigen.hpp"

namespace almond::math::linalg
{
	/// A checked real symmetric form. The eigenbasis is reused for every inverse action.
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	class Metric
	{
	public:
		using Vector = Element<V, T>;
		using Form = Covector<V, T>;
		static constexpr auto n = space_traits<V>::dimension;

		[[nodiscard]] static auto make(const LinearMap<V, V, T>& gram, RankTolerance<T> tolerance = {}) noexcept
			-> std::expected<Metric, NumericError>
		{
			const auto spectrum = symmetric_eigen(gram);
			if (!spectrum)
				return std::unexpected(spectrum.error());
			const auto signature = spectrum->inertia(tolerance);
			if (!signature)
				return std::unexpected(signature.error());
			return Metric{gram, *spectrum, *signature};
		}
		[[nodiscard]] auto inertia() const noexcept -> const Inertia<T>&
		{
			return inertia_;
		}
		[[nodiscard]] auto spectrum() const noexcept -> const SymmetricEigen<V, T>&
		{
			return spectrum_;
		}
		[[nodiscard]] auto positive_definite() const noexcept -> bool
		{
			return inertia_.positive == n;
		}
		/// sqrt(abs(det G)) without materializing the determinant.
		[[nodiscard]] auto volume_density() const noexcept -> std::expected<T, NumericError>
		{
			if (inertia_.zero)
				return std::unexpected(NumericError::singular);
			double log_density{};
			for (const auto x : spectrum_.values)
				log_density += std::log(std::abs(static_cast<double>(x))) / 2;
			const T density = static_cast<T>(std::exp(log_density));
			if (!std::isfinite(density) || density == 0)
				return std::unexpected(NumericError::out_of_range);
			return density;
		}
		[[nodiscard]] auto flat() const noexcept -> const LinearMap<V, dual_t<V>, T>&
		{
			return flat_;
		}
		[[nodiscard]] auto lower(const Vector& value) const noexcept -> Form
		{
			return apply(flat_, value);
		}
		[[nodiscard]] auto contract(const Vector& x, const Vector& y) const noexcept -> T
		{
			return pair(lower(x), y);
		}

		[[nodiscard]] auto raise(const Form& value) const noexcept -> std::expected<Vector, NumericError>
		{
			if (!factorization::finite(value))
				return std::unexpected(NumericError::non_finite);
			if (inertia_.zero)
				return std::unexpected(NumericError::singular);
			Vector result;
			for (std::size_t k = 0; k < n; ++k)
			{
				const auto v = column(spectrum_.vectors, k);
				const T weight = pair(value, v) / spectrum_.values.at(k);
				result += v * weight;
			}
			if (!factorization::finite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		[[nodiscard]] auto inverse() const noexcept -> std::expected<LinearMap<dual_t<V>, V, T>, NumericError>
		{
			LinearMap<dual_t<V>, V, T> result;
			for (std::size_t i = 0; i < n; ++i)
			{
				Form e;
				detail::coordinate(e, i) = 1;
				const auto x = raise(e);
				if (!x)
					return std::unexpected(x.error());
				set_column(result, i, *x);
			}
			return result;
		}
		[[nodiscard]] auto contract(const Form& a, const Form& b) const noexcept -> std::expected<T, NumericError>
		requires(!std::same_as<Form, Vector>)
		{
			const auto x = raise(b);
			if (!x)
				return std::unexpected(x.error());
			if (!factorization::finite(a))
				return std::unexpected(NumericError::non_finite);
			const auto result = pair(a, *x);
			if (!std::isfinite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

	private:
		Metric(const LinearMap<V, V, T>& gram, const SymmetricEigen<V, T>& eigen, Inertia<T> signature) noexcept
			: spectrum_(eigen), inertia_(signature)
		{
			flat_.coefficients() = gram.coefficients();
		}
		LinearMap<V, dual_t<V>, T> flat_;
		SymmetricEigen<V, T> spectrum_;
		Inertia<T> inertia_;
	};

	template <typename V, typename W, typename T>
	[[nodiscard]] auto metric_adjoint(const LinearMap<V, W, T>& a, const Metric<V, T>& from,
	                                  const Metric<W, T>& to) noexcept
		-> std::expected<LinearMap<W, V, T>, NumericError>
	{
		if (!factorization::finite(a))
			return std::unexpected(NumericError::non_finite);
		if (from.inertia().zero || to.inertia().zero)
			return std::unexpected(NumericError::singular);
		const auto covectors = compose(dual_map(a), to.flat());
		LinearMap<W, V, T> result;
		for (std::size_t j = 0; j < space_traits<W>::dimension; ++j)
		{
			const auto x = from.raise(column(covectors, j));
			if (!x)
				return std::unexpected(x.error());
			set_column(result, j, *x);
		}
		return result;
	}
} // namespace almond::math::linalg

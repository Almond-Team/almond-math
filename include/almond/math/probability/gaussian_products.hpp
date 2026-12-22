#pragma once

#include <span>

#include "almond/math/probability/gaussian.hpp"

namespace almond::math::probability
{
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	struct GaussianProduct
	{
		GaussianKernel<V, T> kernel;
		T log_peak, peak;
	};

	namespace gaussian_detail
	{
		template <class V, class T>
		struct Separation
		{
			linalg::Cholesky<V, T> sum;
			T squared;
		};
		template <class V, class T>
		auto separation(const GaussianKernel<V, T>& a, const GaussianKernel<V, T>& b) noexcept
			-> std::expected<Separation<V, T>, NumericError>
		{
			if (a.rank() != a.n || b.rank() != b.n)
				return std::unexpected(NumericError::singular);
			const auto sum = linalg::cholesky(a.covariance() + b.covariance());
			if (!sum)
				return std::unexpected(sum.error());
			const auto z = sum->solve_lower(a.mean() - b.mean());
			if (!z)
				return std::unexpected(z.error());
			T distance{};
			for (std::size_t i = 0; i < a.n; ++i)
			{
				const T v = detail::coordinate(*z, i);
				distance = std::fma(v, v, distance);
			}
			if (!std::isfinite(distance))
				return std::unexpected(NumericError::out_of_range);
			return Separation<V, T>{*sum, distance};
		}
	} // namespace gaussian_detail

	/// Product of unit-peak kernels. The two gain solves avoid subtracting
	/// nearly equal matrices when one component is much broader than the other.
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	[[nodiscard]] auto gaussian_product(const GaussianKernel<V, T>& a, const GaussianKernel<V, T>& b) noexcept
		-> std::expected<GaussianProduct<V, T>, NumericError>
	{
		const auto s = gaussian_detail::separation(a, b);
		if (!s)
			return std::unexpected(s.error());
		const auto ka = s->sum.solve(a.covariance()), kb = s->sum.solve(b.covariance());
		if (!ka || !kb)
			return std::unexpected(!ka ? ka.error() : kb.error());
		const auto p = linalg::transpose(*ka), q = linalg::transpose(*kb);
		const auto m = linalg::apply(q, a.mean()) + linalg::apply(p, b.mean());
		const auto left = linalg::compose(q, a.factor()), right = linalg::compose(p, b.factor());
		linalg::LinearMap<VectorSpace<2 * space_traits<V>::dimension>, V, T> columns;
		for (std::size_t i = 0; i < a.n; ++i)
		{
			linalg::set_column(columns, i, linalg::column(left, i));
			linalg::set_column(columns, i + a.n, linalg::column(right, i));
		}
		auto kernel = GaussianKernel<V, T>::from_factor(m, columns, a.n, {T{}, T{}});
		if (!kernel)
			return std::unexpected(kernel.error());
		const T log_peak = -s->squared / T{2};
		return GaussianProduct<V, T>{*kernel, log_peak, std::exp(log_peak)};
	}

	template <CoordinateSpace V, detail::SupportedCoefficient T>
	[[nodiscard]] auto overlap(const GaussianKernel<V, T>& a, const GaussianKernel<V, T>& b) noexcept
		-> std::expected<T, NumericError>
	{
		const auto p = gaussian_product(a, b);
		if (!p)
			return std::unexpected(p.error());
		const auto log = p->kernel.log_integral();
		if (!log)
			return std::unexpected(log.error());
		const T result = std::exp(*log + p->log_peak);
		if (!std::isfinite(result))
			return std::unexpected(NumericError::out_of_range);
		return result;
	}

	template <detail::SupportedCoefficient T>
	struct GaussianDistance
	{
		T bhattacharyya, hellinger;
	};

	/// Distances compare the normalized laws, irrespective of any field amplitude.
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	[[nodiscard]] auto gaussian_distance(const GaussianKernel<V, T>& a, const GaussianKernel<V, T>& b) noexcept
		-> std::expected<GaussianDistance<T>, NumericError>
	{
		const auto s = gaussian_detail::separation(a, b);
		if (!s)
			return std::unexpected(s.error());
		T log_ratio = s->sum.log_determinant() - T(a.n) * std::log(T{2});
		for (std::size_t i = 0; i < a.n; ++i)
			log_ratio -= std::log(a.axes().lengths[i]) + std::log(b.axes().lengths[i]);
		const auto d = std::max(T{}, s->squared / T{4} + log_ratio / T{2});
		return GaussianDistance<T>{d, std::sqrt(-std::expm1(-d))};
	}

	template <CoordinateSpace V, detail::SupportedCoefficient T = double>
	struct GaussianMoment
	{
		T mass{};
		Element<V, T> mean;
		linalg::LinearMap<V, V, T> covariance;
		static constexpr bool moment_approximation = true;
	};

	/// Online central moments. The update retains inter-centre scatter even
	/// when the absolute coordinates are much larger than their separation.
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	[[nodiscard]] auto merge_moments(std::span<const GaussianMoment<V, T>> components) noexcept
		-> std::expected<GaussianMoment<V, T>, NumericError>
	{
		GaussianMoment<V, T> result{};
		for (const auto& part : components)
		{
			if (!std::isfinite(part.mass) || !gaussian_detail::finite(part.mean))
				return std::unexpected(NumericError::non_finite);
			if (part.mass < 0)
				return std::unexpected(NumericError::invalid_argument);
			auto valid = linalg::psd_factor(part.covariance);
			if (!valid)
				return std::unexpected(valid.error());
			if (part.mass == 0)
				continue;
			if (result.mass == 0)
			{
				result = part;
				continue;
			}
			const auto total = result.mass + part.mass;
			if (!std::isfinite(total))
				return std::unexpected(NumericError::out_of_range);
			const auto w = part.mass / total, v = result.mass / total;
			const auto delta = part.mean - result.mean;
			for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			{
				detail::coordinate(result.mean, i) =
					std::lerp(detail::coordinate(result.mean, i), detail::coordinate(part.mean, i), w);
				for (std::size_t j = 0; j <= i; ++j)
				{
					const T next = v * result.covariance(i, j) + w * part.covariance(i, j) +
					               (w * detail::coordinate(delta, i)) * (v * detail::coordinate(delta, j));
					if (!std::isfinite(next))
						return std::unexpected(NumericError::out_of_range);
					result.covariance(i, j) = result.covariance(j, i) = next;
				}
			}
			result.mass = total;
		}
		if (result.mass == 0)
			return std::unexpected(NumericError::zero_weight);
		return result;
	}

	/// Mixture of normalized Gaussian densities. Masses are relative sampling weights.
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	[[nodiscard]] auto mixture_pdf(std::span<const GaussianMoment<V, T>> components,
	                               const Element<V, T>& point) noexcept -> std::expected<T, NumericError>
	{
		T mass{}, density{};
		for (const auto& item : components)
		{
			if (!std::isfinite(item.mass))
				return std::unexpected(NumericError::non_finite);
			if (item.mass < 0)
				return std::unexpected(NumericError::invalid_argument);
			if (item.mass == 0)
				continue;
			auto kernel = GaussianKernel<V, T>::from_covariance(item.mean, item.covariance);
			if (!kernel)
				return std::unexpected(kernel.error());
			auto log = kernel->log_integral();
			if (!log)
				return std::unexpected(log.error());
			auto sample = kernel->evaluate(point);
			if (!sample)
				return std::unexpected(sample.error());
			mass += item.mass;
			density = std::lerp(density, std::exp(sample->log_value - *log), item.mass / mass);
			if (!std::isfinite(mass) || !std::isfinite(density))
				return std::unexpected(NumericError::out_of_range);
		}
		if (mass == 0)
			return std::unexpected(NumericError::zero_weight);
		return density;
	}
} // namespace almond::math::probability

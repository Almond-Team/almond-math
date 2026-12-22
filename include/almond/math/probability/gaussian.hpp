#pragma once

#include <numbers>
#include <optional>

#include "almond/math/linalg/cholesky.hpp"
#include "almond/math/linalg/psd.hpp"
#include "almond/math/linalg/vector_ops.hpp"
#include "almond/math/tensor/symmetry.hpp"

namespace almond::math::probability
{
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	struct GaussianEvaluation
	{
		bool on_support{};
		T value{}, log_value = -std::numeric_limits<T>::infinity(),
				   squared_distance = std::numeric_limits<T>::infinity();
		Element<V, T> gradient{};
		linalg::LinearMap<V, V, T> hessian{};
	};

	template <CoordinateSpace V, detail::SupportedCoefficient T>
	struct GaussianAxes
	{
		linalg::LinearMap<V, V, T> orientation;
		std::array<T, space_traits<V>::dimension> lengths{};
	};

	namespace gaussian_detail
	{
		using linalg::factorization::finite;
		template <class From, class To, class T>
		auto gram(const linalg::LinearMap<From, To, T>& factor) noexcept
		{
			linalg::LinearMap<To, To, T> result;
			for (std::size_t i = 0; i < space_traits<To>::dimension; ++i)
				for (std::size_t j = 0; j <= i; ++j)
				{
					double v{};
					for (std::size_t k = 0; k < space_traits<From>::dimension; ++k)
						v = std::fma(static_cast<double>(factor(i, k)), static_cast<double>(factor(j, k)), v);
					result(i, j) = result(j, i) = static_cast<T>(v);
				}
			return result;
		}

		/// One-sided Jacobi on B^T. Rotating rows of B also supplies an orthonormal
		/// completion of the image, so distances to a deficient support stay observable.
		template <class Latent, class V, class T>
		auto factor_axes(const linalg::LinearMap<Latent, V, T>& factor) noexcept
			-> std::expected<GaussianAxes<V, T>, NumericError>
		{
			constexpr auto n = space_traits<V>::dimension, m = space_traits<Latent>::dimension;
			if (!finite(factor))
				return std::unexpected(NumericError::non_finite);
			linalg::LinearMap<Latent, V, double> rows;
			auto q = linalg::identity<V, double>();
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < m; ++j)
					rows(i, j) = factor(i, j);
			auto length = [&](std::size_t i)
			{
				double norm{};
				for (std::size_t j = 0; j < m; ++j)
					norm = std::hypot(norm, rows(i, j));
				return norm;
			};
			for (std::size_t sweep = 0;; ++sweep)
			{
				bool changed = false;
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t j = i + 1; j < n; ++j)
					{
						const double a = length(i), b = length(j);
						if (!std::isfinite(a) || !std::isfinite(b))
							return std::unexpected(NumericError::out_of_range);
						// A structurally null row of a rectangular factor can
						// decay into the subnormal range. Normalizing its noise
						// cannot improve the orthogonal basis.
						if (std::min(a, b) < std::numeric_limits<double>::min())
							continue;
						double correlation{};
						for (std::size_t k = 0; k < m; ++k)
							correlation = std::fma(rows(i, k) / a, rows(j, k) / b, correlation);
						if (std::abs(correlation) <= 8 * std::numeric_limits<double>::epsilon())
							continue;
						const double x = a / std::max(a, b), y = b / std::max(a, b);
						const double diff = (y - x) * (y + x), twice = 2 * x * y * correlation;
						if (twice == 0)
							continue;
						const double tangent = twice / (diff + std::copysign(std::hypot(diff, twice), diff));
						const double c = 1 / std::hypot(1., tangent), s = c * tangent;
						auto turn = [&](double& u, double& v)
						{
							const auto first = u;
							u = std::fma(-s, v, c * first);
							v = std::fma(s, first, c * v);
						};
						for (std::size_t k = 0; k < m; ++k)
							turn(rows(i, k), rows(j, k));
						for (std::size_t k = 0; k < n; ++k)
							turn(q(k, i), q(k, j));
						changed = true;
					}
				if (!changed)
					break;
				if (sweep == 63)
					return std::unexpected(NumericError::no_convergence);
			}
			GaussianAxes<V, T> axes;
			for (std::size_t i = 0; i < n; ++i)
			{
				axes.lengths[i] = static_cast<T>(length(i));
				if (!std::isfinite(axes.lengths[i]))
					return std::unexpected(NumericError::out_of_range);
				for (std::size_t k = 0; k < n; ++k)
					axes.orientation(k, i) = static_cast<T>(q(k, i));
				for (auto j = i; j > 0 && axes.lengths[j] > axes.lengths[j - 1]; --j)
				{
					std::swap(axes.lengths[j], axes.lengths[j - 1]);
					for (std::size_t k = 0; k < n; ++k)
						std::swap(axes.orientation(k, j), axes.orientation(k, j - 1));
				}
			}
			if constexpr (m < n)
				for (std::size_t i = m; i < n; ++i)
					axes.lengths[i] = T{};
			return axes;
		}
	} // namespace gaussian_detail

	/// Unit-peak kernel in an ordered Euclidean basis. Rank tolerance acts on
	/// standard deviations, including when input is supplied as a covariance.
	template <CoordinateSpace V, detail::SupportedCoefficient T = double>
	class GaussianKernel
	{
	public:
		using Point = Element<V, T>;
		using Matrix = linalg::LinearMap<V, V, T>;
		using Tolerance = linalg::RankTolerance<T>;
		static constexpr auto n = space_traits<V>::dimension;

		template <CoordinateSpace Latent>
		[[nodiscard]] static auto from_factor(const Point& mean, const linalg::LinearMap<Latent, V, T>& factor,
		                                      std::optional<std::size_t> declared_rank = {},
		                                      Tolerance tolerance = {}) noexcept
			-> std::expected<GaussianKernel, NumericError>
		{
			const auto axes = gaussian_detail::factor_axes(factor);
			if (!axes)
				return std::unexpected(axes.error());
			return make(mean, *axes, declared_rank, tolerance);
		}

		[[nodiscard]] static auto from_covariance(const Point& mean, const Matrix& covariance,
		                                          std::optional<std::size_t> declared_rank = {},
		                                          Tolerance tolerance = {}) noexcept
			-> std::expected<GaussianKernel, NumericError>
		{
			const auto spectrum = linalg::symmetric_eigen(covariance);
			if (!spectrum)
				return std::unexpected(spectrum.error());
			const T roundoff = std::min(tolerance.relative, T(8 * n) * std::numeric_limits<T>::epsilon());
			GaussianAxes<V, T> axes;
			for (std::size_t i = 0; i < n; ++i)
			{
				if (covariance(i, i) < 0)
					return std::unexpected(NumericError::degenerate);
				auto v = spectrum->values[i];
				// A zero eigenvalue of a tilted support can round to either sign.
				// Scale by |q|^T |C| |q| to preserve small independent variances.
				if (v != 0 && std::abs(v) <= roundoff * spectrum->values[0])
				{
					T uncertainty{};
					for (std::size_t j = 0; j < n; ++j)
						for (std::size_t k = 0; k < n; ++k)
							uncertainty += std::abs(roundoff * covariance(j, k) * spectrum->vectors(j, i) *
							                        spectrum->vectors(k, i));
					if (std::abs(v) <= uncertainty)
						v = 0;
				}
				if (v < 0)
					return std::unexpected(NumericError::degenerate);
				axes.lengths[i] = std::sqrt(v);
				for (std::size_t j = 0; j < n; ++j)
					axes.orientation(j, i) = spectrum->vectors(j, i);
			}
			return make(mean, axes, declared_rank, tolerance);
		}
		[[nodiscard]] static auto from_covariance(const Point& mean, const tensor::SymmetricSquare<V, T>& covariance,
		                                          std::optional<std::size_t> declared_rank = {},
		                                          Tolerance tolerance = {}) noexcept
			-> std::expected<GaussianKernel, NumericError>
		{
			Matrix full;
			full.coefficients() = tensor::expand(covariance).coefficients();
			return from_covariance(mean, full, declared_rank, tolerance);
		}

		[[nodiscard]] auto mean() const noexcept -> const Point&
		{
			return mean_;
		}
		[[nodiscard]] auto covariance() const noexcept -> Matrix
		{
			return gaussian_detail::gram(factor());
		}
		[[nodiscard]] auto rank() const noexcept -> std::size_t
		{
			return rank_;
		}
		[[nodiscard]] auto axes() const noexcept -> const GaussianAxes<V, T>&
		{
			return axes_;
		}
		[[nodiscard]] auto factor() const noexcept -> Matrix
		{
			auto result = axes_.orientation;
			for (std::size_t j = 0; j < n; ++j)
				for (std::size_t i = 0; i < n; ++i)
					result(i, j) *= axes_.lengths[j];
			return result;
		}

		[[nodiscard]] auto evaluate(const Point& x,
		                            T support_tolerance = T{32} * std::numeric_limits<T>::epsilon()) const noexcept
			-> std::expected<GaussianEvaluation<V, T>, NumericError>
		{
			if (!gaussian_detail::finite(x))
				return std::unexpected(NumericError::non_finite);
			if (!std::isfinite(support_tolerance) || support_tolerance < 0)
				return std::unexpected(NumericError::invalid_argument);
			GaussianEvaluation<V, T> result;
			std::array<double, n> h{};
			double off{}, distance{}, scale = 1.;
			for (std::size_t k = 0; k < n; ++k)
			{
				double projection{};
				for (std::size_t i = 0; i < n; ++i)
				{
					const double delta = static_cast<double>(detail::coordinate(x, i)) - detail::coordinate(mean_, i);
					projection = std::fma(delta, static_cast<double>(axes_.orientation(i, k)), projection);
					scale = std::max(scale, std::abs(delta));
				}
				if (k >= rank_)
				{
					off = std::hypot(off, projection);
					continue;
				}
				const double z = projection / axes_.lengths[k];
				distance = std::fma(z, z, distance);
				for (std::size_t i = 0; i < n; ++i)
					h[i] = std::fma(z / axes_.lengths[k], static_cast<double>(axes_.orientation(i, k)), h[i]);
			}
			if (off > support_tolerance * scale)
				return result;
			result.on_support = true;
			result.squared_distance = static_cast<T>(distance);
			if (!std::isfinite(result.squared_distance))
				return std::unexpected(NumericError::out_of_range);
			result.log_value = -result.squared_distance / T{2};
			result.value = std::exp(result.log_value);
			if (result.value == 0)
				return result;
			for (std::size_t i = 0; i < n; ++i)
			{
				detail::coordinate(result.gradient, i) = static_cast<T>(-result.value * h[i]);
				for (std::size_t j = 0; j <= i; ++j)
				{
					double precision{};
					for (std::size_t k = 0; k < rank_; ++k)
					{
						const double s = axes_.lengths[k];
						precision += (axes_.orientation(i, k) / s) * (axes_.orientation(j, k) / s);
					}
					result.hessian(i, j) = result.hessian(j, i) =
						static_cast<T>(result.value * (h[i] * h[j] - precision));
				}
			}
			if (!gaussian_detail::finite(result.gradient) || !gaussian_detail::finite(result.hessian))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		[[nodiscard]] auto half_extents(T radius) const noexcept -> std::expected<Point, NumericError>
		{
			if (!std::isfinite(radius) || radius < 0)
				return std::unexpected(NumericError::invalid_argument);
			Point result;
			const auto f = factor();
			for (std::size_t i = 0; i < n; ++i)
			{
				T norm{};
				for (std::size_t j = 0; j < rank_; ++j)
					norm = std::hypot(norm, f(i, j));
				detail::coordinate(result, i) = radius * norm;
			}
			if (!gaussian_detail::finite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		[[nodiscard]] static auto level_radius(T threshold) noexcept -> std::expected<T, NumericError>
		{
			if (!(threshold > 0 && threshold <= 1))
				return std::unexpected(NumericError::invalid_argument);
			return std::sqrt(-T{2} * std::log(threshold));
		}
		template <CoordinateSpace Out>
		[[nodiscard]] auto transport(const linalg::LinearMap<V, Out, T>& a, const Element<Out, T>& translation = {},
		                             Tolerance tolerance = {}) const noexcept
			-> std::expected<GaussianKernel<Out, T>, NumericError>
		{
			return GaussianKernel<Out, T>::from_factor(linalg::apply(a, mean_) + translation,
			                                           linalg::compose(a, factor()), {}, tolerance);
		}

		[[nodiscard]] auto log_integral() const noexcept -> std::expected<T, NumericError>
		{
			if (rank_ != n)
				return std::unexpected(NumericError::singular);
			T log = T(n) * std::log(T{2} * std::numbers::pi_v<T>) / T{2};
			for (auto s : axes_.lengths)
				log += std::log(s);
			return log;
		}
		[[nodiscard]] auto integral() const noexcept -> std::expected<T, NumericError>
		{
			const auto log = log_integral();
			if (!log)
				return std::unexpected(log.error());
			const auto value = std::exp(*log);
			if (!std::isfinite(value))
				return std::unexpected(NumericError::out_of_range);
			return value;
		}

	private:
		GaussianKernel(const Point& mean, const GaussianAxes<V, T>& axes, std::size_t rank)
			: mean_(mean), axes_(axes), rank_(rank)
		{}
		static auto make(const Point& mean, GaussianAxes<V, T> axes, std::optional<std::size_t> declared_rank,
		                 Tolerance tolerance) -> std::expected<GaussianKernel, NumericError>
		{
			if (!gaussian_detail::finite(mean))
				return std::unexpected(NumericError::non_finite);
			const auto rank = linalg::factorization::classify(linalg::RankMethod::singular_values, n, tolerance,
			                                                  [&](std::size_t i)
			                                                  {
																  return axes.lengths[i];
															  });
			if (!rank)
				return std::unexpected(rank.error());
			if (declared_rank && *declared_rank != rank->count)
				return std::unexpected(NumericError::degenerate);
			for (auto i = rank->count; i < n; ++i)
				axes.lengths[i] = 0;
			GaussianKernel result{mean, axes, rank->count};
			if (!gaussian_detail::finite(result.covariance()))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}
		Point mean_;
		GaussianAxes<V, T> axes_;
		std::size_t rank_;
	};
} // namespace almond::math::probability

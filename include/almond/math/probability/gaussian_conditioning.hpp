#pragma once

#include "almond/math/probability/gaussian.hpp"
#include "almond/math/probability/multivariate_normal.hpp"
#include "almond/math/spaces/direct_sum.hpp"

namespace almond::math::probability
{
	/// Joint moments in (X,U) order. The rectangular cross block maps U to X.
	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T = double>
	struct GaussianBlocks
	{
		using Joint = DirectSum<X, U>;
		Element<X, T> mean_x;
		Element<U, T> mean_u;
		linalg::LinearMap<X, X, T> xx;
		linalg::LinearMap<U, X, T> xu;
		linalg::LinearMap<U, U, T> uu;

		[[nodiscard]] auto mean() const noexcept
		{
			return join<Joint>(mean_x, mean_u);
		}
		[[nodiscard]] auto covariance() const noexcept
		{
			linalg::LinearMap<Joint, Joint, T> result;
			set_map_block<0, 0>(result, xx);
			set_map_block<0, 1>(result, xu);
			set_map_block<1, 0>(result, linalg::transpose(xu));
			set_map_block<1, 1>(result, uu);
			return result;
		}
		[[nodiscard]] static auto from_joint(const Element<Joint, T>& mean,
		                                     const linalg::LinearMap<Joint, Joint, T>& form) noexcept
			-> std::expected<GaussianBlocks, NumericError>
		{
			if (!detail::finite(mean) || !detail::finite(form))
				return std::unexpected(NumericError::non_finite);
			for (std::size_t i = 0; i < space_traits<Joint>::dimension; ++i)
				for (std::size_t j = 0; j < i; ++j)
					if (form(i, j) != form(j, i))
						return std::unexpected(NumericError::invalid_argument);
			return GaussianBlocks{extract<0>(mean), extract<1>(mean), map_block<0, 0>(form), map_block<0, 1>(form),
			                      map_block<1, 1>(form)};
		}
	};

	template <CoordinateSpace X, detail::SupportedCoefficient T>
	struct GaussianSlice
	{
		Element<X, T> mean;
		linalg::LinearMap<X, X, T> covariance;
		linalg::LinearMap<X, X, T> factor;
		std::size_t rank{};
		T log_peak{};

		/// Probability normalization is owned by MultivariateNormal, never by log_peak.
		[[nodiscard]] auto normal(Support domain, linalg::RankTolerance<double> tolerance = {}) const noexcept
			-> std::expected<MultivariateNormal<X, X>, NumericError>
		{
			Element<X, double> m;
			linalg::LinearMap<X, X, double> f;
			for (std::size_t i = 0; i < space_traits<X>::dimension; ++i)
			{
				detail::coordinate(m, i) = detail::coordinate(mean, i);
				for (std::size_t j = 0; j < space_traits<X>::dimension; ++j)
					f(i, j) = factor(i, j);
			}
			auto law = MultivariateNormal<X, X>::from_factor(domain, m, f, tolerance);
			if (law && law->rank().count != rank)
				return std::unexpected(NumericError::ill_conditioned);
			return law;
		}
	};

	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T = double>
	struct PreparedConditioning
	{
		Element<X, T> mean_x;
		Element<U, T> mean_u;
		linalg::Cholesky<U, T> observed;
		linalg::LinearMap<U, X, T> coupling;
		linalg::LinearMap<X, X, T> factor;
		linalg::LinearMap<X, X, T> covariance;
		std::size_t rank{};

		[[nodiscard]] auto evaluate(const Element<U, T>& u) const noexcept
			-> std::expected<GaussianSlice<X, T>, NumericError>
		{
			if (!detail::finite(u))
				return std::unexpected(NumericError::non_finite);
			const auto z = observed.solve_lower(u - mean_u);
			if (!z)
				return std::unexpected(z.error());
			const auto centre = mean_x + linalg::apply(coupling, *z);
			T log{};
			for (std::size_t i = 0; i < space_traits<U>::dimension; ++i)
			{
				const auto v = detail::coordinate(*z, i);
				log = std::fma(-T{0.5} * v, v, log);
			}
			if (!std::isfinite(log) || !detail::finite(centre))
				return std::unexpected(NumericError::out_of_range);
			return GaussianSlice<X, T>{centre, covariance, factor, rank, log};
		}
		[[nodiscard]] auto gain() const noexcept -> std::expected<linalg::LinearMap<U, X, T>, NumericError>
		{
			linalg::LinearMap<U, X, T> result;
			const auto rhs = linalg::transpose(coupling);
			for (std::size_t i = 0; i < space_traits<X>::dimension; ++i)
			{
				const auto col = observed.solve_transposed_lower(linalg::column(rhs, i));
				if (!col)
					return std::unexpected(col.error());
				for (std::size_t j = 0; j < space_traits<U>::dimension; ++j)
					result(i, j) = detail::coordinate(*col, j);
			}
			return result;
		}
	};

	namespace gaussian_detail
	{
		template <class V, class T>
		auto validate_symmetric(const linalg::LinearMap<V, V, T>& form) noexcept -> std::expected<void, NumericError>
		{
			if (!finite(form))
				return std::unexpected(NumericError::non_finite);
			for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
				for (std::size_t j = 0; j < i; ++j)
					if (form(i, j) != form(j, i))
						return std::unexpected(NumericError::invalid_argument);
			return {};
		}
	} // namespace gaussian_detail

	/// Covariance path. A single matrix RHS solve supplies the complete gain,
	/// including correlation between condition coordinates.
	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T>
	[[nodiscard]] auto prepare_conditioning(const GaussianBlocks<X, U, T>& joint,
	                                        linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<PreparedConditioning<X, U, T>, NumericError>
	{
		if (!detail::finite(joint.mean_x) || !detail::finite(joint.mean_u) || !detail::finite(joint.xu))
			return std::unexpected(NumericError::non_finite);
		const auto valid = gaussian_detail::validate_symmetric(joint.xx);
		if (!valid)
			return std::unexpected(valid.error());
		const auto c = linalg::cholesky(joint.uu);
		if (!c)
			return std::unexpected(c.error() == NumericError::degenerate ? NumericError::singular : c.error());
		const auto kt = c->solve(linalg::transpose(joint.xu));
		if (!kt)
			return std::unexpected(kt.error());
		const auto k = linalg::transpose(*kt);
		auto s = joint.xx - linalg::compose(joint.xu, *kt);
		// Exact constraints may leave roundoff after the Cholesky solve
		// and subtraction. Only clean cancellation relative to the input.
		const T roundoff =
			std::min(tolerance.relative, T(4 * space_traits<U>::dimension + 2) * std::numeric_limits<T>::epsilon());
		for (std::size_t i = 0; i < space_traits<X>::dimension; ++i)
			for (std::size_t j = 0; j <= i; ++j)
			{
				if (std::abs(s(i, j)) <= roundoff * std::abs(joint.xx(i, j)))
					s(i, j) = 0;
				s(j, i) = s(i, j);
			}
		const auto kernel = GaussianKernel<X, T>::from_covariance({}, s, {}, tolerance);
		if (!kernel)
			return std::unexpected(kernel.error());
		const auto coupling = linalg::compose(k, c->lower);
		if (!detail::finite(coupling))
			return std::unexpected(NumericError::out_of_range);
		return PreparedConditioning<X, U, T>{joint.mean_x,         joint.mean_u,  *c, coupling, kernel->factor(),
		                                     kernel->covariance(), kernel->rank()};
	}

	/// Square-root path. Apply right Givens rotations to the reordered [Bu;Bx].
	/// Zeros in the unused columns are exact. No normal equations or downdate.
	template <CoordinateSpace X, CoordinateSpace U, CoordinateSpace Latent, detail::SupportedCoefficient T>
	[[nodiscard]] auto prepare_conditioning(const Element<X, T>& mean_x, const Element<U, T>& mean_u,
	                                        const linalg::LinearMap<Latent, DirectSum<X, U>, T>& factor,
	                                        linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<PreparedConditioning<X, U, T>, NumericError>
	{
		constexpr auto nx = space_traits<X>::dimension, nu = space_traits<U>::dimension, n = nx + nu;
		constexpr auto count = space_traits<Latent>::dimension, width = std::max(n, count);
		if (!detail::finite(mean_x) || !detail::finite(mean_u) || !detail::finite(factor))
			return std::unexpected(NumericError::non_finite);
		if (count < nu)
			return std::unexpected(NumericError::singular);
		if (tolerance.absolute < 0 || tolerance.relative < 0 || !std::isfinite(tolerance.absolute) ||
		    !std::isfinite(tolerance.relative))
			return std::unexpected(NumericError::invalid_argument);
		std::array<std::array<double, width>, n> rows{};
		std::array<double, n> norms{};
		for (std::size_t i = 0; i < n; ++i)
			for (std::size_t k = 0; k < count; ++k)
			{
				rows[i][k] = factor(i < nu ? i + nx : i - nu, k);
				norms[i] = std::hypot(norms[i], rows[i][k]);
			}
		for (std::size_t i = 0; i < n; ++i)
		{
			for (std::size_t j = i + 1; j < width; ++j)
			{
				const double a = rows[i][i], b = rows[i][j];
				if (b == 0)
					continue;
				const double r = std::hypot(a, b), c = a / r, s = b / r;
				if (!std::isfinite(r))
					return std::unexpected(NumericError::out_of_range);
				rows[i][i] = r;
				rows[i][j] = 0;
				for (std::size_t k = i + 1; k < n; ++k)
				{
					const double x = rows[k][i], y = rows[k][j];
					rows[k][i] = std::fma(c, x, s * y);
					rows[k][j] = std::fma(c, y, -s * x);
				}
			}
			if (rows[i][i] < 0)
				for (std::size_t k = i; k < n; ++k)
					rows[k][i] = -rows[k][i];
			if (i < nu && rows[i][i] <= std::max(double(tolerance.absolute), norms[i] * tolerance.relative))
				return std::unexpected(NumericError::singular);
		}
		PreparedConditioning<X, U, T> result{};
		result.mean_x = mean_x;
		result.mean_u = mean_u;
		for (std::size_t i = 0; i < nu; ++i)
			for (std::size_t j = 0; j <= i; ++j)
				result.observed.lower(i, j) = static_cast<T>(rows[i][j]);
		for (std::size_t i = 0; i < nx; ++i)
		{
			for (std::size_t j = 0; j < nu; ++j)
				result.coupling(i, j) = static_cast<T>(rows[i + nu][j]);
			for (std::size_t j = 0; j <= i; ++j)
			{
				const double v = rows[i + nu][j + nu];
				// Roundoff of an exactly dependent input row is relative to that row.
				if (std::abs(v) > 8 * std::numeric_limits<double>::epsilon() * norms[i + nu])
					result.factor(i, j) = static_cast<T>(v);
			}
		}
		if (!detail::finite(result.observed.lower) || !detail::finite(result.coupling))
			return std::unexpected(NumericError::out_of_range);
		auto qr = linalg::qr(result.factor);
		if (!qr)
			return std::unexpected(qr.error());
		auto rank = linalg::numerical_rank(*qr, tolerance);
		if (!rank)
			return std::unexpected(rank.error());
		result.rank = rank->count;
		if (result.rank < nx)
		{
			auto kernel = GaussianKernel<X, T>::from_factor({}, result.factor, {}, tolerance);
			if (!kernel)
				return std::unexpected(kernel.error());
			result.factor = kernel->factor();
			result.rank = kernel->rank();
		}
		result.covariance = gaussian_detail::gram(result.factor);
		if (!detail::finite(result.covariance))
			return std::unexpected(NumericError::out_of_range);
		return result;
	}

	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T>
	[[nodiscard]] auto condition(const GaussianBlocks<X, U, T>& joint, const Element<U, T>& u,
	                             linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<GaussianSlice<X, T>, NumericError>
	{
		auto prepared = prepare_conditioning(joint, tolerance);
		if (!prepared)
			return std::unexpected(prepared.error());
		return prepared->evaluate(u);
	}
	template <CoordinateSpace X, CoordinateSpace U, CoordinateSpace Latent, detail::SupportedCoefficient T>
	[[nodiscard]] auto condition(const Element<X, T>& mean_x, const Element<U, T>& mean_u,
	                             const linalg::LinearMap<Latent, DirectSum<X, U>, T>& factor, const Element<U, T>& u,
	                             linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<GaussianSlice<X, T>, NumericError>
	{
		auto prepared = prepare_conditioning(mean_x, mean_u, factor, tolerance);
		if (!prepared)
			return std::unexpected(prepared.error());
		return prepared->evaluate(u);
	}

	/// The X marginal remains defined for singular C, including deterministic U.
	template <CoordinateSpace X, CoordinateSpace U, detail::SupportedCoefficient T>
	[[nodiscard]] auto marginal(const GaussianBlocks<X, U, T>& joint, linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<GaussianSlice<X, T>, NumericError>
	{
		if (!detail::finite(joint.mean_x) || !detail::finite(joint.mean_u))
			return std::unexpected(NumericError::non_finite);
		const auto valid = linalg::psd_factor(joint.covariance(), tolerance);
		if (!valid)
			return std::unexpected(valid.error());
		auto kernel = GaussianKernel<X, T>::from_covariance(joint.mean_x, joint.xx, {}, tolerance);
		if (!kernel)
			return std::unexpected(kernel.error());
		return GaussianSlice<X, T>{joint.mean_x, joint.xx, kernel->factor(), kernel->rank(), T{}};
	}

	template <CoordinateSpace X, CoordinateSpace U, CoordinateSpace Latent, detail::SupportedCoefficient T>
	[[nodiscard]] auto marginal(const Element<X, T>& mean_x, const Element<U, T>& mean_u,
	                            const linalg::LinearMap<Latent, DirectSum<X, U>, T>& factor,
	                            linalg::RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<GaussianSlice<X, T>, NumericError>
	{
		if (!detail::finite(mean_u) || !detail::finite(factor))
			return std::unexpected(NumericError::non_finite);
		linalg::LinearMap<Latent, X, T> block;
		for (std::size_t j = 0; j < space_traits<Latent>::dimension; ++j)
			linalg::set_column(block, j, extract<0>(linalg::column(factor, j)));
		auto kernel = GaussianKernel<X, T>::from_factor(mean_x, block, {}, tolerance);
		if (!kernel)
			return std::unexpected(kernel.error());
		return GaussianSlice<X, T>{mean_x, kernel->covariance(), kernel->factor(), kernel->rank(), T{}};
	}
} // namespace almond::math::probability

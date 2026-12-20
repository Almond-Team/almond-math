#pragma once
#include "almond/math/lie/update.hpp"

namespace almond::math::lie
{
	namespace series
	{
		/// Upper right block of exp([[X,H],[0,X]]). Scale H independently by linearity.
		template <typename V, typename T>
		[[nodiscard]] auto exp_derivative(const linalg::LinearMap<V, V, T>& x,
		                                  const linalg::LinearMap<V, V, T>& h) noexcept
			-> std::expected<linalg::LinearMap<V, V, T>, NumericError>
		{
			constexpr auto n = space_traits<V>::dimension;
			const T scale = norm_one(h);
			if (!detail::finite(h) || !std::isfinite(scale))
				return std::unexpected(NumericError::out_of_range);
			if (scale == 0)
				return h;
			linalg::Mat<2 * n, 2 * n, T> block;
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
				{
					block(i, j) = block(n + i, n + j) = x(i, j);
					block(i, n + j) = h(i, j) / scale;
				}
			auto m = exponential(block);
			if (!m)
				return std::unexpected(m.error());
			linalg::LinearMap<V, V, T> result;
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
					result(i, j) = (*m)(i, n + j) * scale;
			return result;
		}
		/// Only the diagonal and upper right block of each power are needed in the log series.
		template <typename V, typename T>
		[[nodiscard]] auto log_derivative(const linalg::LinearMap<V, V, T>& m,
		                                  const linalg::LinearMap<V, V, T>& h) noexcept
			-> std::expected<linalg::LinearMap<V, V, T>, NumericError>
		{
			const auto x = m - linalg::identity<V, T>();
			const T r = norm_one(x);
			if (r > T{0.5})
				return std::unexpected(NumericError::branch_cut);
			auto power = x, upper = h;
			linalg::LinearMap<V, V, T> result;
			T bound = 1;
			for (unsigned k = 1; k <= 96; ++k)
			{
				result += upper * (k % 2 ? T{1} : T{-1}) / static_cast<T>(k);
				bound *= r;
				if (bound / (1 - r) <= std::numeric_limits<T>::epsilon())
					return result;
				upper = linalg::compose(power, h) + linalg::compose(upper, x);
				power = linalg::compose(power, x);
			}
			return std::unexpected(NumericError::no_convergence);
		}
	} // namespace series
	/// Matrix-free in tangent coordinates. Right-sided actions reuse the left formula at -x.
	template <typename F, typename T, typename A = void>
	class Jacobian
	{
	public:
		using X = Tangent<F, T, A>;
		using Y = Cotangent<F, T, A>;
		using M = typename Group<F, T, A>::Matrix;
		[[nodiscard]] static auto make(const X& x, Side side) noexcept -> std::expected<Jacobian, NumericError>
		{
			auto a = hat(side == Side::left ? x : -x);
			auto m = series::exponential(a);
			if (!m)
				return std::unexpected(m.error());
			auto inv = linalg::try_inverse(*m, group_detail::tolerance<T>);
			if (!inv)
				return std::unexpected(inv.error());
			return Jacobian{a, *m, *inv};
		}
		[[nodiscard]] auto apply(const X& v) const noexcept -> std::expected<X, NumericError>
		{
			auto d = series::exp_derivative(a_, hat(v));
			if (!d)
				return std::unexpected(d.error());
			return vee<F>(linalg::compose(*d, inverse_));
		}
		[[nodiscard]] auto transpose(const Y& v) const noexcept -> std::expected<Y, NumericError>
		{
			auto d = series::exp_derivative(linalg::transpose(a_),
			                                linalg::compose(dual_matrix(v), linalg::transpose(inverse_)));
			if (!d)
				return std::unexpected(d.error());
			return pull(*d);
		}
		[[nodiscard]] auto solve(const X& v) const noexcept -> std::expected<X, NumericError>
		{
			if (!local())
				return std::unexpected(NumericError::branch_cut);
			auto d = series::log_derivative(m_, linalg::compose(hat(v), m_));
			if (!d)
				return std::unexpected(d.error());
			return vee<F>(*d);
		}
		[[nodiscard]] auto solve_transpose(const Y& v) const noexcept -> std::expected<Y, NumericError>
		{
			if (!local())
				return std::unexpected(NumericError::branch_cut);
			auto d = series::log_derivative(linalg::transpose(m_), dual_matrix(v));
			if (!d)
				return std::unexpected(d.error());
			return pull(linalg::compose(*d, linalg::transpose(m_)));
		}

	private:
		Jacobian(M a, M m, M inverse) noexcept : a_(a), m_(m), inverse_(inverse) {}
		[[nodiscard]] auto local() const noexcept -> bool
		{
			// Guard against wrapping onto the identity after a full turn.
			return series::norm_one(a_) <= T{1} &&
			       series::norm_one(m_ - linalg::identity<VectorSpace<F::size, A>, T>()) <= T{0.5};
		}
		static auto pull(const M& m) noexcept -> std::expected<Y, NumericError>
		{
			if (!detail::finite(m))
				return std::unexpected(NumericError::out_of_range);
			return algebra_detail::collect<F, T, A, true>(m);
		}
		M a_, m_, inverse_;
	};
} // namespace almond::math::lie

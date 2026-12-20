#pragma once
#include "almond/math/lie/adjoint.hpp"
namespace almond::math::lie
{
	namespace series
	{
		template <typename V, typename T>
		[[nodiscard]] auto norm_one(const linalg::LinearMap<V, V, T>& x) noexcept -> T
		{
			T result{};
			for (std::size_t j = 0; j < space_traits<V>::dimension; ++j)
			{
				T column{};
				for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
					column += std::abs(x(i, j));
				result = std::max(result, column);
			}
			return result;
		}
		/// [8/8] diagonal Pade approximant after scaling to the half-unit ball.
		template <typename V, typename T>
		[[nodiscard]] auto exponential(linalg::LinearMap<V, V, T> x) noexcept
			-> std::expected<linalg::LinearMap<V, V, T>, NumericError>
		{
			if (!detail::finite(x))
				return std::unexpected(NumericError::non_finite);
			T norm = norm_one(x);
			if (!std::isfinite(norm))
				return std::unexpected(NumericError::out_of_range);
			int count{};
			while (norm > T{0.5})
			{
				norm /= 2;
				x = x * T{0.5};
				++count;
			}
			auto term = linalg::identity<V, T>(), p = term, q = term;
			for (int k = 1; k <= 8; ++k)
			{
				term = linalg::compose(term, x) * (static_cast<T>(9 - k) / static_cast<T>(k * (17 - k)));
				p += term;
				q += (k % 2 ? -term : term);
			}
			auto inv = linalg::try_inverse(q, 8 * std::numeric_limits<T>::epsilon());
			if (!inv)
				return std::unexpected(inv.error());
			auto result = linalg::compose(*inv, p);
			for (int i = 0; i < count; ++i)
			{
				result = linalg::compose(result, result);
				if (!detail::finite(result))
					return std::unexpected(NumericError::out_of_range);
			}
			return result;
		}
		template <typename V, typename T>
		[[nodiscard]] auto logarithm(const linalg::LinearMap<V, V, T>& m, std::size_t iterations = 96) noexcept
			-> std::expected<linalg::LinearMap<V, V, T>, NumericError>
		{
			if (!detail::finite(m))
				return std::unexpected(NumericError::non_finite);
			auto x = m - linalg::identity<V, T>();
			const T r = norm_one(x);
			if (r > T{0.5})
				return std::unexpected(NumericError::branch_cut);
			linalg::LinearMap<V, V, T> result;
			auto power = x;
			auto bound = r;
			for (std::size_t k = 1; k <= iterations; ++k)
			{
				result += power * (k % 2 ? T{1} : T{-1}) / static_cast<T>(k);
				bound *= r;
				if (bound / (static_cast<T>(k + 1) * (1 - r)) <= std::numeric_limits<T>::epsilon() * r)
					return result;
				power = linalg::compose(power, x);
			}
			return std::unexpected(NumericError::no_convergence);
		}
		template <typename F, typename T, typename A>
		[[nodiscard]] auto connected(const Group<F, T, A>& g) noexcept -> bool
		{
			if constexpr (requires { component(g); })
				return component(g).connected();
			else if constexpr (std::same_as<F, Linear<F::n>>)
				return linalg::determinant(g.matrix()) > 0;
			else
				return true;
		}
	} // namespace series
	template <typename F, typename T, typename A>
	[[nodiscard]] auto matrix_exp(Tangent<F, T, A> x) noexcept -> std::expected<Group<F, T, A>, NumericError>
	{
		using G = Group<F, T, A>;
		auto a = hat(x);
		if constexpr (F::spin)
		{
			if (!detail::finite(a))
				return std::unexpected(NumericError::non_finite);
			int count{};
			while (series::norm_one(a) > T{0.5})
			{
				a = a * T{0.5};
				++count;
			}
			const auto m = series::exponential(a);
			if (!m)
				return std::unexpected(m.error());
			auto result = G::from_matrix(*m, spin::canonical_lift);
			for (int i = 0; i < count && result; ++i)
				result = lie::compose(*result, *result);
			return result;
		}
		else
		{
			auto m = series::exponential(a);
			if (!m)
				return std::unexpected(m.error());
			return G::from_matrix(*m);
		}
	}
	template <typename F, typename T, typename A>
	[[nodiscard]] auto matrix_log(const Group<F, T, A>& g, std::size_t iterations = 96) noexcept
		-> std::expected<Tangent<F, T, A>, NumericError>
	{
		if (!series::connected(g))
			return std::unexpected(NumericError::wrong_component);
		auto m = series::logarithm(g.matrix(), iterations);
		if (!m)
			return std::unexpected(m.error());
		auto x = vee<F>(*m);
		if (!x)
			return std::unexpected(x.error());
		auto check = matrix_exp(*x);
		if (!check)
			return std::unexpected(check.error());
		if constexpr (F::spin)
			if (spin::alignment(g.representative(), check->representative()) <= 0)
				return std::unexpected(NumericError::branch_cut);
		if (series::norm_one(check->matrix() - g.matrix()) > group_detail::tolerance<T>)
			return std::unexpected(NumericError::no_convergence);
		return x;
	}
} // namespace almond::math::lie

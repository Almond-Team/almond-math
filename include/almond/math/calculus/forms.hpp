#pragma once
#include "almond/math/calculus/chart_nabla.hpp"
#include "almond/math/exterior/duality.hpp"

namespace almond::math::calculus
{
	/// The map varies with the argument, so differentiating this field also differentiates its basis.
	template <class Op, class F, class A>
	auto pullback_field(Op op, F map, A form)
	{
		return [op, map, form]<class B>(const Element<typename Op::V, B>& x)
		{
			const auto y = map(x);
			using W = typename decltype(y)::space_type;
			linalg::LinearMap<typename Op::V, W, B> j;
			for (std::size_t k = 0; k < Op::n; ++k)
			{
				auto v = op.partial(map, x, k);
				for (std::size_t i = 0; i < space_traits<W>::dimension; ++i)
					j(i, k) = v[i];
			}
			return exterior::pullback(j, form(y));
		};
	}
	template <class V, class T, std::size_t K>
	requires(K > 0)
	constexpr auto interior(const Element<V, T>& v, const exterior::Form<V, K, T>& w)
	{
		return exterior::basis::contract<true, dual_t<V>, 1, K, T>(exterior::vector(v), w);
	}
	template <class Op, class X, class Y>
	auto lie_bracket(Op op, X a, Y b)
	{
		return [op, a, b](const auto& x)
		{
			auto u = a(x), v = b(x);
			std::remove_cvref_t<decltype(x)> out;
			for (std::size_t i = 0; i < Op::n; ++i)
				out += op.partial(b, x, i) * u[i] - op.partial(a, x, i) * v[i];
			return out;
		};
	}
	template <std::size_t K, class Op, class X, class A>
	auto lie_derivative(Op op, X field, A form)
	{
		return [op, field, form]<class B>(const Element<typename Op::V, B>& x)
		{
			exterior::Form<typename Op::V, K, B> out;
			if constexpr (K > 0)
				out += op.template d<K - 1>(
					[&](const auto& y)
					{
						return interior(field(y), form(y));
					})(x);
			if constexpr (K < Op::n)
				out += interior(field(x), op.template d<K>(form)(x));
			return out;
		};
	}

	template <class Op, class F>
	auto star(Op op, F form)
	{
		return [op, form](const auto& x)
		{
			auto g = op.geometry(x);
			auto w = exterior::basis::image(g.sharp, form(x));
			return exterior::complement(w, op.orientation()) * g.density;
		};
	}
	struct BelowDegreeZero
	{
		static constexpr std::size_t size = 0;
	};
	template <std::size_t K, class Op, class F>
	requires(K <= Op::n)
	auto codifferential(Op op, F form)
	{
		if constexpr (K == 0)
			return [](const auto&)
			{
				return BelowDegreeZero{};
			};
		else
		{
			auto result = star(op, op.template d<Op::n - K>(star(op, form)));
			return [result](const auto& x)
			{
				if constexpr ((Op::n * (K + 1) + 1) % 2 == 1)
					return -result(x);
				else
					return result(x);
			};
		}
	}

	namespace forms
	{
		template <class V, class T, std::size_t... I>
		auto sum(std::index_sequence<I...>) -> std::tuple<exterior::Form<V, I, T>...>;
	}
	template <class V, class T>
	using FormSum = decltype(forms::sum<V, T>(std::make_index_sequence<space_traits<V>::dimension + 1>{}));
	template <std::size_t K, class V, class T>
	auto homogeneous(const exterior::KVector<V, K, T>& w)
	{
		FormSum<dual_t<V>, T> result;
		std::get<K>(result) = w;
		return result;
	}
	/// Interior differential expression. Boundary traces for the Green identity are explicit.
	template <class Op, class F>
	auto hodge_dirac(Op op, F f)
	{
		return [op, f]<class B>(const Element<typename Op::V, B>& x)
		{
			FormSum<typename Op::V, B> out;
			auto accumulate = [&]<std::size_t K>()
			{
				auto component = [&](const auto& y)
				{
					return std::get<K>(f(y));
				};
				if constexpr (K > 0)
					std::get<K - 1>(out) += codifferential<K>(op, component)(x);
				if constexpr (K < Op::n)
					std::get<K + 1>(out) += op.template d<K>(component)(x);
			};
			[&]<std::size_t... K>(std::index_sequence<K...>)
			{
				(accumulate.template operator()<K>(), ...);
			}(std::make_index_sequence<Op::n + 1>{});
			return out;
		};
	}
	enum class TraceCondition
	{
		absolute,
		relative
	};
	/// Boundary term <trace alpha, i_n beta> after restriction to the boundary.
	template <class V, class T, std::size_t K>
	auto green_trace(const Element<V, T>& unit_normal, const exterior::Form<V, K, T>& alpha,
	                 const exterior::Form<V, K + 1, T>& beta, TraceCondition condition,
	                 T tolerance = 64 * std::numeric_limits<T>::epsilon()) -> std::expected<T, NumericError>
	{
		if (!(tolerance >= 0) || !std::isfinite(tolerance) || !linalg::factorization::finite(alpha) ||
		    !linalg::factorization::finite(beta) || !linalg::factorization::finite(unit_normal) ||
		    std::abs(linalg::dot(unit_normal, unit_normal) - 1) > tolerance)
			return std::unexpected(NumericError::invalid_argument);
		auto normal = interior(unit_normal, beta);
		auto trace = alpha;
		if constexpr (K > 0)
			trace -= exterior::wedge(exterior::vector(linalg::euclidean_covector(unit_normal)),
			                         interior(unit_normal, alpha));
		T norm{}, value{};
		for (std::size_t i = 0; i < space_traits<typename decltype(trace)::space_type>::dimension; ++i)
		{
			T a = exterior::basis::component(trace, i), b = exterior::basis::component(normal, i);
			norm = std::hypot(norm, condition == TraceCondition::absolute ? b : a);
			value += a * b;
		}
		if (norm > tolerance)
			return std::unexpected(NumericError::invalid_argument);
		return value;
	}
} // namespace almond::math::calculus

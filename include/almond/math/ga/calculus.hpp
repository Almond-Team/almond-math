#pragma once
#include "almond/math/calculus/chart_nabla.hpp"
#include "almond/math/ga/sparse.hpp"
namespace almond::math::ga
{
	enum class Side
	{
		left,
		right
	};
	namespace detail
	{
		template <class A, class T, std::size_t... M>
		auto packed(const SparseMV<A, T, M...>& y)
		{
			Element<VectorSpace<sizeof...(M), A>, T> result;
			std::size_t i{};
			for (auto& a : y.coefficients())
				result[i++] = a;
			return result;
		}
		template <class A, class T>
		auto packed(const Element<A, T>& y)
		{
			return y;
		}
		template <class A, class T, std::size_t... M, class R>
		auto unpack(const SparseMV<A, T, M...>&, const R& x)
		{
			SparseMV<A, T, M...> y;
			std::size_t i{};
			for (auto& a : y.coefficients())
				a = x[i++];
			return y;
		}
		template <class A, class T>
		auto unpack(const Element<A, T>&, const Element<A, T>& x)
		{
			return x;
		}
		template <class A, class T, std::size_t... M, class V, std::size_t... I>
		auto axis(const SparseMV<A, T, M...>&, const Element<V, T>& v, std::index_sequence<I...>)
		{
			static_assert(std::same_as<V, typename algebra_traits<A>::base_space> &&
			              ((algebra_traits<A>::metric_type::entries[I] == 1) && ...));
			return SparseMV<A, T, (std::size_t{1} << I)...>{{v[I]...}};
		}
		template <class A, class T, class V, std::size_t... I>
		auto axis(const Element<A, T>&, const Element<V, T>& v, std::index_sequence<I...>)
		{
			static_assert(std::same_as<V, typename algebra_traits<A>::base_space> &&
			              ((algebra_traits<A>::metric_type::entries[I] == 1) && ...));
			return embed_vector<A>(v);
		}
	} // namespace detail
	template <class Op, class F>
	auto directional(const Op& op, F f, const typename Op::Point& p, const Element<typename Op::V, typename Op::T>& v)
	{
		return op.evaluate(
			[&](const auto& x)
			{
				auto coefficients = [&](const auto& y)
				{
					return detail::packed(f(y));
				};
				auto r = op.partial(coefficients, x, 0) * v[0];
				for (std::size_t i = 1; i < Op::n; ++i)
					r += op.partial(coefficients, x, i) * v[i];
				if (!calculus::fd::finite(r))
					throw calculus::local::Failure{NumericError::non_finite};
				return detail::unpack(f(x), r);
			},
			p);
	}
	/// f returns ambient coefficients. Express a moving basis inside f to differentiate it too.
	template <Side S = Side::left, class Op, class F>
	auto geometric_derivative(const Op& op, F f, const typename Op::Point& p)
	{
		return op.evaluate(
			[&](const auto& x)
			{
				auto frame = coordinates::prepare_frame(op.chart(), p);
				if (!frame)
					throw calculus::local::Failure{frame.error()};
				auto reciprocal = linalg::transpose(frame->reciprocal);
				auto term = [&](std::size_t i)
				{
					auto a = op.partial(
						[&](const auto& y)
						{
							return detail::packed(f(y));
						},
						x, i);
					auto d = detail::unpack(f(x), a);
					auto axis = linalg::column(reciprocal, i);
					auto b = detail::axis(
						d, axis,
						std::make_index_sequence<space_traits<typename decltype(axis)::space_type>::dimension>{});
					if constexpr (S == Side::left)
						return geometric_product(b, d);
					else
						return geometric_product(d, b);
				};
				auto r = term(0);
				for (std::size_t i = 1; i < Op::n; ++i)
					r = r + term(i);
				if (!calculus::fd::finite(detail::packed(r)))
					throw calculus::local::Failure{NumericError::non_finite};
				return r;
			},
			p);
	}
	/// Differentiate J(u)v(u) or an orthonormal moving frame obtained by Gram-Schmidt.
	enum class Basis
	{
		coordinate,
		orthonormal
	};
	template <Basis Mode = Basis::coordinate, class Op, class F>
	auto moving_vector(Op op, F f)
	{
		return [op, f]<class T>(const Element<typename Op::V, T>& x)
		{
			using C = std::remove_cvref_t<decltype(op.chart())>;
			using W = typename C::World;
			auto v = f(x);
			Element<W, T> sum;
			std::array<Element<W, T>, Op::n> axes{};
			for (std::size_t i = 0; i < Op::n; ++i)
			{
				auto b = op.partial(op.chart().formula, x, i);
				if constexpr (Mode == Basis::orthonormal)
				{
					auto inner = [](const auto& a, const auto& y)
					{
						T s{};
						for (std::size_t k = 0; k < space_traits<W>::dimension; ++k)
							s = s + a[k] * y[k];
						return s;
					};
					for (std::size_t j = 0; j < i; ++j)
						b = b - axes[j] * inner(b, axes[j]);
					using std::sqrt;
					auto norm = sqrt(inner(b, b));
					if (!(calculus::local::scalar(norm) > 0))
						throw calculus::local::Failure{NumericError::singular};
					b = b * (coefficient_traits<T>::one() / norm);
					axes[i] = b;
				}
				sum += b * v[i];
			}
			return sum;
		};
	}
	template <class Op, class F>
	auto surface_derivative(const Op& op, F ambient, const typename Op::Point& p,
	                        const Element<typename Op::V, typename Op::T>& v)
	{
		return op.evaluate(
			[&](const auto& x)
			{
				auto frame = coordinates::prepare_frame(op.chart(), p);
				if (!frame)
					throw calculus::local::Failure{frame.error()};
				auto full = op.partial(ambient, x, 0) * v[0];
				for (std::size_t i = 1; i < Op::n; ++i)
					full += op.partial(ambient, x, i) * v[i];
				if (!calculus::fd::finite(full))
					throw calculus::local::Failure{NumericError::non_finite};
				auto tangent = linalg::apply(frame->tangent_projector(), full);
				struct Parts
				{
					decltype(full) ambient, tangential, normal;
				};
				return Parts{full, tangent, full - tangent};
			},
			p);
	}
} // namespace almond::math::ga

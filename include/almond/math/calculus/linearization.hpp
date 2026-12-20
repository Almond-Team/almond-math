#pragma once

#include <algorithm>

#include "almond/math/calculus/forward.hpp"
#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/numbers/quaternion_extensions.hpp"

namespace almond::math::calculus
{
	template <typename V, typename Map>
	struct Linearization
	{
		V value;
		Map jacobian;
	};
	template <typename T, typename V>
	struct ValueGradient
	{
		T value;
		V gradient;
	};

	namespace ad
	{
		template <typename A, typename B>
		struct Axes;
		template <std::size_t... A, std::size_t... B>
		struct Axes<Shape<A...>, Shape<B...>>
		{
			using type = Shape<A..., B...>;
		};
	} // namespace ad
	template <typename From, typename To>
	struct DerivativeSpace {};
	template <typename Space, typename T>
	struct TensorCovector
	{
		Element<Space, T> coefficients;
	};
} // namespace almond::math::calculus
namespace almond::math
{
	template <typename From, typename To>
	struct space_traits<calculus::DerivativeSpace<From, To>>
	{
		using shape_type = typename calculus::ad::Axes<typename space_traits<To>::shape_type,
		                                               typename space_traits<From>::shape_type>::type;
		static constexpr std::size_t dimension = shape_type::size;
	};
} // namespace almond::math
namespace almond::math::calculus
{
	template <typename From, typename To, typename T>
	using TensorDifferential = Element<DerivativeSpace<From, To>, T>;

	template <std::size_t N = 1, typename F, typename From, detail::SupportedCoefficient T>
	[[nodiscard]] auto linearize(F&& f, const Element<From, T>& x)
	{
		const auto columns = value_and_jacobian<N>(f, at(x)).value();
		using Y = decltype(columns.value);
		using To = typename Y::space_type;
		if constexpr (detail::is_vector_space<To> && detail::is_vector_space<From>)
		{
			linalg::LinearMap<From, To, T> matrix;
			for (std::size_t i = 0; i < columns.columns.size(); ++i)
				linalg::set_column(matrix, i, columns.columns.at(i));
			return Linearization{columns.value, matrix};
		}
		else
		{
			TensorDifferential<From, To, T> tensor;
			std::size_t j = 0;
			detail::visit_indices(decltype(tensor)::shape_type::extents,
			                      [&](auto index)
			                      {
									  const auto n = columns.columns.size();
									  tensor.at(index) = ad::entry(columns.columns.at(j % n), j / n);
									  ++j;
									  return true;
								  });
			return Linearization{columns.value, tensor};
		}
	}
	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] auto apply(const TensorDifferential<From, To, T>& d, const Element<From, T>& x) -> Element<To, T>
	{
		return ad::map(Element<To, T>{},
		               [&](T, std::size_t row)
		               {
						   T result{};
						   for (std::size_t col = 0; col < space_traits<From>::dimension; ++col)
							   result += ad::entry(d, row * space_traits<From>::dimension + col) * ad::entry(x, col);
						   return result;
					   });
	}
	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] auto pullback(const TensorDifferential<From, To, T>& d, const TensorCovector<To, T>& w)
		-> TensorCovector<From, T>
	{
		return {ad::map(Element<From, T>{},
		                [&](T, std::size_t col)
		                {
							T result{};
							for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
								result += ad::entry(d, row * space_traits<From>::dimension + col) *
								          ad::entry(w.coefficients, row);
							return result;
						})};
	}
	template <std::size_t N = 1, typename F, typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto value_and_gradient(F&& f, const Element<Space, T>& x)
	{
		const auto cols = value_and_jacobian<N>(f, at(x)).value();
		Element<Space, T> grad;
		for (std::size_t i = 0; i < cols.columns.size(); ++i)
			grad.at({i}) = cols.columns.at(i);
		return ValueGradient{cols.value, grad};
	}
	template <typename F, typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto differential(F&& f, const Element<Space, T>& x) -> linalg::Covector<Space, T>
	{
		return linalg::euclidean_covector(value_and_gradient(f, x).gradient);
	}
	template <typename F, detail::SupportedCoefficient T>
	[[nodiscard]] auto jvp(F&& f, const Arguments<linalg::Quat<T>>& x, const Direction<linalg::Quat<T>>& v)
	{
		const auto output = std::invoke(f, numbers::DualQuat<T>{std::get<0>(x.values), std::get<0>(v.values)});
		return DifferentialValue{output.real, output.imaginary};
	}
	template <typename F, detail::SupportedCoefficient T, int S>
	[[nodiscard]] auto jvp(F&& f, const Arguments<numbers::Extension<T, S>>& x,
	                       const Direction<numbers::Extension<T, S>>& v)
	{
		using N = numbers::Extension<T, S>;
		const auto& p = std::get<0>(x.values);
		const auto& d = std::get<0>(v.values);
		auto result = std::invoke(f, numbers::Extension<Jet<T>, S>{{p.real, d.real}, {p.imaginary, d.imaginary}});
		return DifferentialValue{N{result.real.real, result.imaginary.real},
		                         N{result.real.imaginary, result.imaginary.imaginary}};
	}
} // namespace almond::math::calculus

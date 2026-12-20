#pragma once

#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/tensor/product.hpp"

namespace almond::math::tensor
{
	/// The source is contravariant. The output factors precede the source factors.
	template <CoordinateSpace From, CoordinateSpace To, detail::ValueCoefficient T>
	using Map = Value<T, To, dual_t<From>>;

	template <typename From, typename To, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto as_tensor(const linalg::LinearMap<From, To, T>& matrix) noexcept -> Map<From, To, T>
	{
		Map<From, To, T> result;
		std::size_t index = 0;
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
			for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
				detail::coordinate(result, index++) = matrix(row, column);
		return result;
	}

	template <CoordinateSpace From, CoordinateSpace To, typename Space, detail::ValueCoefficient T>
	requires std::same_as<Space, TensorProduct<To, dual_t<From>>>
	[[nodiscard]] constexpr auto as_map(const Element<Space, T>& tensor) noexcept -> linalg::LinearMap<From, To, T>
	{
		linalg::LinearMap<From, To, T> result;
		std::size_t index = 0;
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
			for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
				result(row, column) = detail::coordinate(tensor, index++);
		return result;
	}

	template <CoordinateSpace A, CoordinateSpace B, MultiplicativeCoefficient T>
	[[nodiscard]] constexpr auto outer_product(const Element<A, T>& x, const Element<B, T>& y) noexcept
		-> Value<T, A, B>
	{
		Value<T, A, B> result;
		std::size_t n = 0;
		for (std::size_t i = 0; i < space_traits<A>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<B>::dimension; ++j)
				detail::coordinate(result, n++) = detail::coordinate(x, i) * detail::coordinate(y, j);
		return result;
	}

	/// The second factor varies fastest in each logical matrix index.
	template <typename U, typename V, typename W, typename X, CommutativeCoefficient T>
	[[nodiscard]] constexpr auto kronecker(const linalg::LinearMap<U, V, T>& a,
	                                       const linalg::LinearMap<W, X, T>& b) noexcept
		-> linalg::LinearMap<TensorProduct<U, W>, TensorProduct<V, X>, T>
	{
		linalg::LinearMap<TensorProduct<U, W>, TensorProduct<V, X>, T> result;
		constexpr auto rows = space_traits<X>::dimension;
		constexpr auto columns = space_traits<W>::dimension;
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<U>::dimension; ++j)
				for (std::size_t k = 0; k < rows; ++k)
					for (std::size_t l = 0; l < columns; ++l)
						result(i * rows + k, j * columns + l) = a(i, j) * b(k, l);
		return result;
	}

	template <typename U, typename V, typename W, typename X, LinearCoefficient T>
	requires CommutativeCoefficient<T>
	[[nodiscard]] constexpr auto pushforward(const linalg::LinearMap<U, V, T>& a, const linalg::LinearMap<W, X, T>& b,
	                                         const Value<T, U, W>& input) noexcept -> Value<T, V, X>
	{
		// Apply the factors separately, without constructing the Kronecker matrix.
		linalg::LinearMap<dual_t<W>, U, T> entries;
		std::size_t ordinal = 0;
		for (std::size_t i = 0; i < space_traits<U>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<W>::dimension; ++j)
				entries(i, j) = detail::coordinate(input, ordinal++);
		const auto values = linalg::compose(linalg::compose(a, entries), linalg::dual_map(b));
		Value<T, V, X> result;
		ordinal = 0;
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<X>::dimension; ++j)
				detail::coordinate(result, ordinal++) = values(i, j);
		return result;
	}
} // namespace almond::math::tensor

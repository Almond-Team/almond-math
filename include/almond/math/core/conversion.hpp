#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <functional>
#include <type_traits>

#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/numeric_error.hpp"

namespace almond::math::numeric
{
	template <std::size_t Rank>
	struct CoefficientError
	{
		NumericError error;
		Index<Rank> index;
	};

	/// The callback receives a coefficient and its lexicographic position.
	template <class X, class F>
	[[nodiscard]] constexpr auto map_coefficients(const X& value, F&& f)
	{
		if constexpr (detail::is_element<X>)
		{
			using U = std::remove_cvref_t<std::invoke_result_t<F&, const typename X::coefficient_type&, std::size_t>>;
			Element<typename X::space_type, U> result;
			std::size_t i = 0;
			detail::visit_indices(X::shape_type::extents,
			                      [&](auto index)
			                      {
									  result.at(index) = std::invoke(f, value.at(index), i++);
									  return true;
								  });
			return result;
		}
		else
			return std::invoke(f, value, std::size_t{});
	}

	/// A callback returning expected<U, NumericError> stops at the first failing coefficient.
	template <class X, class F>
	[[nodiscard]] constexpr auto try_map_coefficients(const X& value, F&& f)
	{
		if constexpr (detail::is_element<X>)
		{
			using Entry =
				std::remove_cvref_t<std::invoke_result_t<F&, const typename X::coefficient_type&, std::size_t>>;
			using U = typename Entry::value_type;
			static_assert(std::same_as<typename Entry::error_type, NumericError>);
			using Error = CoefficientError<X::shape_type::rank>;
			using Result = std::expected<Element<typename X::space_type, U>, Error>;
			Result result;
			std::size_t i = 0;
			detail::visit_indices(X::shape_type::extents,
			                      [&](auto index)
			                      {
									  auto entry = std::invoke(f, value.at(index), i++);
									  if (!entry)
									  {
										  result = std::unexpected(Error{entry.error(), index});
										  return false;
									  }
									  result->at(index) = *entry;
									  return true;
								  });
			return result;
		}
		else
			return std::invoke(f, value, std::size_t{});
	}
} // namespace almond::math::numeric

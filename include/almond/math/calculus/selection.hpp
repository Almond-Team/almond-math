#pragma once

#include <algorithm>
#include <array>
#include <expected>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/core/element.hpp"

namespace almond::math::calculus
{
	template <typename... X>
	struct Arguments
	{
		std::tuple<X...> values;
	};
	template <typename... X>
	struct Direction
	{
		std::tuple<X...> values;
	};
	template <typename... X>
	[[nodiscard]] auto at(X... values) -> Arguments<X...>
	{
		return {{std::move(values)...}};
	}
	template <typename... X>
	[[nodiscard]] auto along(X... values) -> Direction<X...>
	{
		return {{std::move(values)...}};
	}
	struct Block
	{
		std::size_t argument, first;
		std::optional<std::size_t> count;
	};
	[[nodiscard]] constexpr auto argument(std::size_t index) -> Block
	{
		return {index, 0, {}};
	}
	[[nodiscard]] constexpr auto component(std::size_t arg, std::size_t i) -> Block
	{
		return {arg, i, 1};
	}
	[[nodiscard]] constexpr auto block(std::size_t arg, std::size_t start, std::size_t length) -> Block
	{
		return {arg, start, length};
	}
	struct Selection
	{
		std::vector<Block> blocks;
	};
	template <std::same_as<Block>... B>
	[[nodiscard]] auto wrt(B... blocks) -> Selection
	{
		return {{blocks...}};
	}
	enum class SelectionError
	{
		range,
		overlap,
		empty
	};
	namespace ad
	{
		template <typename T>
		constexpr auto width() -> std::size_t
		{
			if constexpr (detail::is_element<T>)
				return T::shape_type::size;
			else
				return 1;
		}
		template <typename X, typename F>
		auto map(const X& value, F&& f)
		{
			if constexpr (detail::is_element<X>)
			{
				using U = std::invoke_result_t<F, typename X::coefficient_type, std::size_t>;
				Element<typename X::space_type, U> result;
				std::size_t i = 0;
				detail::visit_indices(X::shape_type::extents,
				                      [&](auto index)
				                      {
										  result.at(index) = f(value.at(index), i++);
										  return true;
									  });
				return result;
			}
			else
				return f(value, 0);
		}
		template <typename X>
		auto entry(const X& value, std::size_t logical)
		{
			if constexpr (detail::is_element<X>)
			{
				Index<X::shape_type::rank> index{};
				for (auto k = index.size(); k != 0; --k)
				{
					const auto extent = X::shape_type::extents.at(k - 1);
					index.at(k - 1) = logical % extent;
					logical /= extent;
				}
				return value.at(index);
			}
			else
				return value;
		}
	} // namespace ad
	template <typename... X>
	[[nodiscard]] auto selected(const Arguments<X...>&, const Selection& selection)
		-> std::expected<std::vector<std::size_t>, SelectionError>
	{
		constexpr std::array<std::size_t, sizeof...(X)> widths{ad::width<X>()...};
		std::vector<std::size_t> result;
		std::vector<bool> used((ad::width<X>() + ... + 0));
		if (selection.blocks.empty())
		{
			for (std::size_t i = 0; i < used.size(); ++i)
				result.push_back(i);
			return result;
		}
		for (auto b : selection.blocks)
		{
			if (b.argument >= widths.size())
				return std::unexpected(SelectionError::range);
			const auto size = widths.at(b.argument);
			const auto count = b.count.value_or(size);
			if (count == 0)
				return std::unexpected(SelectionError::empty);
			if (b.first >= size || count > size - b.first)
				return std::unexpected(SelectionError::range);
			std::size_t start = b.first;
			for (std::size_t a = 0; a < b.argument; ++a)
				start += widths.at(a);
			for (std::size_t i = start; i < start + count; ++i)
			{
				if (used[i])
					return std::unexpected(SelectionError::overlap);
				used[i] = true;
				result.push_back(i);
			}
		}
		return result;
	}
} // namespace almond::math::calculus

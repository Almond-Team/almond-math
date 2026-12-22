#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <vector>

namespace almond::math::graph
{
	struct NodeId
	{
		std::uint64_t owner{}, generation{};
		std::size_t index{};
		auto operator==(const NodeId&) const -> bool = default;
	};
	template <typename T>
	requires(std::is_object_v<T> && !std::is_array_v<T> && std::is_same_v<T, std::remove_cv_t<T>>)
	struct Port
	{
		using value_type = T;
		NodeId node;
	};
	template <typename T>
	struct InputPort
	{
		NodeId node;
		std::size_t slot;
	};
	template <typename R, typename... Inputs>
	struct Operation
	{
		Port<R> result;

		template <std::size_t I>
		requires(I < sizeof...(Inputs))
		[[nodiscard]] constexpr auto input() const noexcept
		{
			using Argument = std::tuple_element_t<I, std::tuple<Inputs...>>;
			return InputPort<Argument>{result.node, I};
		}
	};
	struct Descriptor
	{
		std::type_index type{typeid(void)}, coefficient{typeid(void)}, space{typeid(void)}, role{typeid(void)};
		std::vector<std::size_t> shape;
		auto operator==(const Descriptor&) const -> bool = default;
	};
} // namespace almond::math::graph

namespace almond::math::graph
{
	template <typename T>
	[[nodiscard]] auto describe() -> Descriptor
	{
		Descriptor result;
		result.type = typeid(T);
		result.coefficient = typeid(T);
		if constexpr (requires { typename T::coefficient_type; })
			result.coefficient = typeid(typename T::coefficient_type);
		if constexpr (requires {
						  typename T::space_type;
						  T::shape_type::extents;
					  })
		{
			result.space = typeid(typename T::space_type*);
			const auto& extents = T::shape_type::extents;
			result.shape.assign(extents.begin(), extents.end());
		}
		if constexpr (requires {
						  typename T::frame_type;
						  T::role;
					  })
		{
			result.space = typeid(typename T::frame_type*);
			result.role = typeid(std::integral_constant<decltype(T::role), T::role>);
			if constexpr (requires { std::integral_constant<std::size_t, T::dimension>{}; })
				result.shape = {T::dimension};
		}
		return result;
	}
} // namespace almond::math::graph

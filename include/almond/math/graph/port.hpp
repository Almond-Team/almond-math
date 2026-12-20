#pragma once

#include <cstddef>
#include <cstdint>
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
	struct Port
	{
		using value_type = T;
		NodeId node;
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
			result.shape = {3};
		}
		return result;
	}
} // namespace almond::math::graph

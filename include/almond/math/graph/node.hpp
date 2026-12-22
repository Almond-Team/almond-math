#pragma once

#include <expected>
#include <functional>
#include <initializer_list>
#include <ranges>
#include <span>
#include <string>

#include "almond/math/graph/cache.hpp"
#include "almond/math/graph/port.hpp"
#include "almond/math/graph/storage.hpp"

namespace almond::math::graph
{
	enum class Kind
	{
		input,
		constant,
		operation,
		guard,
		output
	};
	enum class Error
	{
		foreign,
		stale,
		unknown,
		missing,
		duplicate,
		type,
		shape,
		role,
		space,
		cycle,
		domain,
		record_again,
		unbound,
		missing_rule
	};
	struct Failure
	{
		Error reason;
		NodeId node;
		std::size_t slot{};
	};
	// Specialize for user-defined views whose storage belongs to another value.
	template <typename T>
	inline constexpr bool borrowed_value =
		std::is_pointer_v<T> || std::ranges::borrowed_range<T> || requires(const T& t) {
			typename T::element_type;
			t.data();
		} || requires(const T& t) { t.strides(); } || requires(const T& t) { t.soa(); };

	template <typename T>
	inline constexpr bool borrowed_value<std::reference_wrapper<T>> = true;
	template <typename T>
	inline constexpr bool borrowed_value<std::initializer_list<T>> = true;

	using Kernel = std::expected<void, Error> (*)(const void*, const internal::Slot*, const std::size_t*,
	                                              internal::Slot&);
	struct Node
	{
		Kind kind;
		std::string name;
		Descriptor result;
		std::span<const Descriptor> inputs;
		const internal::TypeOps* type;
		std::shared_ptr<const void> payload{};
		Kernel invoke{};
		std::size_t owner_slot = internal::none;
		bool borrowed{};
	};
	namespace internal
	{
		[[nodiscard]] auto new_owner() noexcept -> std::uint64_t;
	}
} // namespace almond::math::graph

namespace almond::math::graph
{
	struct Identity
	{
		std::uint64_t owner = internal::new_owner(), generation = 1;
		[[nodiscard]] auto id(std::size_t index) const noexcept -> NodeId
		{
			return {owner, generation, index};
		}
		[[nodiscard]] auto validate(NodeId node, std::size_t count) const noexcept -> std::expected<void, Failure>;
	};
	[[nodiscard]] auto compatible(const Descriptor& source, const Descriptor& destination) noexcept
		-> std::expected<void, Error>;
} // namespace almond::math::graph

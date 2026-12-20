#pragma once

#include <any>
#include <expected>
#include <functional>
#include <span>
#include <string>

#include "almond/math/graph/cache.hpp"
#include "almond/math/graph/port.hpp"

namespace almond::math::graph
{
	enum class Kind
	{
		input,
		constant,
		operation,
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
	using Arguments = std::span<const std::any* const>;
	using Kernel = std::function<std::expected<std::any, Error>(Arguments)>;
	struct Node
	{
		Kind kind;
		std::string name;
		Descriptor result;
		std::span<const Descriptor> inputs;
		Kernel evaluate;
		std::any constant;
		std::size_t (*measure)(const std::any&){};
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

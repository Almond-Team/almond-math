#include <atomic>

#include "almond/math/graph/node.hpp"

auto almond::math::graph::internal::new_owner() noexcept -> std::uint64_t
{
	static std::atomic<std::uint64_t> next{1};
	return next.fetch_add(1, std::memory_order_relaxed);
}

namespace almond::math::graph
{
	auto Identity::validate(NodeId node, std::size_t count) const noexcept -> std::expected<void, Failure>
	{
		if (node.owner != owner)
			return std::unexpected(Failure{Error::foreign, node});
		if (node.generation != generation)
			return std::unexpected(Failure{Error::stale, node});
		if (node.index >= count)
			return std::unexpected(Failure{Error::unknown, node});
		return {};
	}
	auto compatible(const Descriptor& source, const Descriptor& destination) noexcept -> std::expected<void, Error>
	{
		if (source.shape != destination.shape)
			return std::unexpected(Error::shape);
		if (source.coefficient != destination.coefficient)
			return std::unexpected(Error::type);
		if (source.role != destination.role)
			return std::unexpected(Error::role);
		if (source.space != destination.space)
			return std::unexpected(Error::space);
		if (source.type != destination.type)
			return std::unexpected(Error::type);
		return {};
	}
} // namespace almond::math::graph

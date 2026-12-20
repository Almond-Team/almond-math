#pragma once

#include <span>
#include <vector>

#include "almond/math/graph/relation.hpp"

namespace almond::math::graph
{
	class RelationBuilder
	{
	public:
		template <typename T, typename R>
		void connect(Port<T> source, Port<R> consumer, std::size_t slot = 0)
		{
			relations_.push_back({source.node, consumer.node, slot});
		}
		[[nodiscard]] auto relations() const& noexcept -> std::span<const Relation>
		{
			return relations_;
		}
		void reset() noexcept
		{
			relations_.clear();
		}

	private:
		std::vector<Relation> relations_;
	};
} // namespace almond::math::graph

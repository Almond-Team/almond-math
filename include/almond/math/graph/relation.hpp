#pragma once

#include "almond/math/graph/port.hpp"

namespace almond::math::graph
{
	/// The source has a single output. Each consumer slot has one supplier.
	struct Relation
	{
		NodeId source, destination;
		std::size_t slot;
	};
} // namespace almond::math::graph

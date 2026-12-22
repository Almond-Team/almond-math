#pragma once

#include <benchmark/benchmark.h>
#include <span>

#include "almond/math/graph.hpp"

namespace almond::math::benchmarks::chain
{
	using Scalar = graph::Port<double>;

	// Powers of two make the reference exact for all tested lengths and both inputs.
	inline auto advance(double x) -> double
	{
		return x + 0.125;
	}

	inline void declare(graph::NodeBuilder& nodes, std::span<Scalar> ports)
	{
		ports.front() = nodes.input<double>("x");
		for (auto& port : ports.subspan(1))
			port = nodes.operation<double, double>("advance", advance);
	}

	inline void wire(graph::RelationBuilder& edges, std::span<const Scalar> ports)
	{
		for (std::size_t i = 1; i < ports.size(); ++i)
			edges.connect(ports[i - 1], ports[i]);
	}

	inline auto prepare(std::span<Scalar> ports) -> graph::Plan
	{
		graph::NodeBuilder nodes;
		graph::RelationBuilder edges;
		declare(nodes, ports);
		wire(edges, ports);
		return graph::finalize(nodes, edges).value();
	}
} // namespace almond::math::benchmarks::chain

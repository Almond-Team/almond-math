#include <algorithm>
#include <numeric>
#include <ranges>

#include "almond/math/graph/plan.hpp"

namespace almond::math::graph
{
	auto finalize(const NodeBuilder& nodes, const RelationBuilder& edges) -> std::expected<Plan, Failure>
	{
		auto data = std::make_shared<Plan::Data>();
		const auto id = nodes.identity();
		data->identity = id;
		const auto count = nodes.nodes().size();
		auto& steps = data->steps;
		steps.reserve(count);
		for (const auto& node : nodes.nodes())
			steps.push_back({node, std::pmr::vector<std::size_t>(node.inputs.size(), count, &data->edges),
			                 std::pmr::vector<std::size_t>(&data->edges)});
		for (auto [source, dest, slot] : edges.relations())
		{
			for (auto port : {source, dest})
			{
				if (auto valid = id.validate(port, count); !valid)
					return std::unexpected(valid.error());
			}
			auto& target = steps[dest.index];
			if (slot >= target.operands.size())
				return std::unexpected(Failure{Error::unknown, dest, slot});
			if (target.operands[slot] != count)
				return std::unexpected(Failure{Error::duplicate, dest, slot});
			auto result = compatible(steps[source.index].node.result, target.node.inputs[slot]);
			if (!result)
				return std::unexpected(Failure{result.error(), dest, slot});
			target.operands[slot] = source.index;
		}
		std::vector<std::size_t> incoming(count);
		auto& order = data->order;
		order.reserve(count);
		bool ordered = true;
		for (std::size_t index = 0; index < count; ++index)
		{
			auto& step = steps[index];
			const auto& node = step.node;
			if (node.kind == Kind::input)
			{
				step.binding = data->inputs.size();
				data->inputs.push_back(index);
			}
			if (node.kind == Kind::operation || node.kind == Kind::input)
			{
				auto& types = data->types;
				const auto it = std::ranges::find(types, node.type);
				step.pool = static_cast<std::size_t>(it - types.begin());
				if (it == types.end())
					types.push_back(node.type);
			}
			// Constants, output aliases and guards have no pool and require individual setup.
			if (step.pool != 0)
				data->uniform_pool = false;
			if (node.borrowed && node.owner_slot == internal::none)
				return std::unexpected(Failure{Error::missing, id.id(index)});
			if (node.owner_slot != internal::none)
			{
				if (node.owner_slot >= step.operands.size())
					return std::unexpected(Failure{Error::unknown, id.id(index), node.owner_slot});
				step.owner = step.operands[node.owner_slot];
			}
			const auto& operands = steps[index].operands;
			for (std::size_t slot = 0; slot < operands.size(); ++slot)
			{
				const auto parent = operands[slot];
				if (parent == count)
					return std::unexpected(Failure{Error::missing, id.id(index), slot});
				ordered = ordered && parent < index;
				auto& children = steps[parent].consumers;
				// Two uses in one expression are two operands but a single scheduling dependency.
				if (children.empty() || children.back() != index)
				{
					children.push_back(index);
					++incoming[index];
				}
			}
			if (!incoming[index])
				order.push_back(index);
		}
		// At this point order contains exactly the vertices with no predecessors.
		// A single input among several roots would leave independent cached branches.
		data->single_input_root = order.size() == 1 && steps[order.front()].node.kind == Kind::input;
		// Recorders emit producers before consumers. Keep independent branches contiguous.
		if (ordered)
		{
			order.resize(count);
			std::iota(order.begin(), order.end(), std::size_t{});
			return Plan{std::move(data)};
		}
		for (std::size_t i = 0; i < order.size(); ++i)
		{
			for (auto child : steps[order[i]].consumers)
				if (--incoming[child] == 0)
					order.push_back(child);
		}
		if (order.size() != count)
		{
			std::size_t index = 0;
			while (!incoming[index])
				++index;
			// Follow remaining incoming edges until inside the cycle.
			for (std::size_t i = 0; i < count; ++i)
				index = *std::ranges::find_if(steps[index].operands,
				                              [&](auto p)
				                              {
												  return incoming[p] != 0;
											  });
			return std::unexpected(Failure{Error::cycle, id.id(index)});
		}
		return Plan{std::move(data)};
	}

	auto Plan::required(std::span<const NodeId> outputs) const -> std::expected<std::vector<std::size_t>, Failure>
	{
		std::vector<bool> used(steps().size());
		for (auto port : outputs)
		{
			if (auto valid = identity().validate(port, used.size()); !valid)
				return std::unexpected(valid.error());
			used[port.index] = true;
		}
		std::vector<std::size_t> selected;
		selected.reserve(order().size());
		for (auto index : order() | std::views::reverse)
		{
			if (!used[index])
				continue;
			selected.push_back(index);
			for (auto operand : steps()[index].operands)
				used[operand] = true;
		}
		std::ranges::reverse(selected);
		return selected;
	}
} // namespace almond::math::graph

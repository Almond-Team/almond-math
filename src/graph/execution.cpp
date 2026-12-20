#include <ranges>

#include "almond/math/graph/execution.hpp"

namespace almond::math::graph
{
	Execution::Execution(Plan plan)
		: plan_{std::move(plan)}, bindings_(plan_.steps().size()), cache_(bindings_.size()), inputs_(bindings_.size()),
		  values_(inputs_.size())
	{}

	void Execution::release()
	{
		for (auto index : retained_)
			values_[index].reset();
		retained_.clear();
	}

	auto Execution::bind(NodeId port, std::any value, internal::Binding binding) -> std::expected<void, Failure>
	{
		if (auto valid = plan_.identity().validate(port, inputs_.size()); !valid)
			return valid;
		const auto& node = plan_.steps()[port.index].node;
		if (node.kind != Kind::input || node.result.type != value.type())
			return std::unexpected(Failure{Error::type, port});
		release();
		if (!binding.version || bindings_[port.index].version != binding.version)
			invalidate(port.index);
		bindings_[port.index] = binding;
		inputs_[port.index] = std::move(value);
		return {};
	}

	auto Execution::run(std::span<const NodeId> outputs) -> std::expected<void, Failure>
	{
		release();
		for (std::size_t i = 0; i < bindings_.size(); ++i)
			if (bindings_[i].borrowed && !bindings_[i].version)
				invalidate(i);
		const auto selected = plan_.required(outputs);
		if (!selected)
			return std::unexpected(selected.error());
		const auto steps = plan_.steps();
		std::vector<std::size_t> uses(steps.size());
		for (auto output : outputs)
			++uses[output.index];
		// Snapshot cache hits before inserting values that could evict them.
		std::vector<std::any> work(steps.size());
		for (auto index : *selected | std::views::reverse)
		{
			if (uses[index] == 0)
				continue;
			auto& slot = cache_[index];
			if (slot.value.has_value())
			{
				work[index] = slot.value;
				++stats_.hits;
				slot.stamp = ++clock_;
				continue;
			}
			for (auto operand : steps[index].operands)
				++uses[operand];
		}

		// Keep intermediate slots private until the complete request succeeds.
		std::vector<const std::any*> args;
		for (auto index : *selected)
		{
			const auto& [node, operands, consumers] = steps[index];
			const auto id = plan_.identity().id(index);
			auto& entry = cache_[index];
			if (uses[index] == 0 || work[index].has_value())
				continue;
			if (node.kind == Kind::constant)
				work[index] = node.constant;
			else if (node.kind == Kind::input)
			{
				if (!inputs_[index].has_value())
					return std::unexpected(Failure{Error::unbound, id});
				work[index] = inputs_[index];
			}
			else
			{
				args.clear();
				for (auto operand : operands)
					args.push_back(&work[operand]);
				++stats_.evaluations;
				++entry.evaluations;
				auto result = node.evaluate(args);
				if (!result)
					return std::unexpected(Failure{result.error(), id});
				work[index] = std::move(*result);
				if (budget_)
					save(index, work[index]);
			}
			for (auto operand : operands)
				if (--uses[operand] == 0)
					work[operand].reset();
		}
		for (auto output : outputs)
		{
			if (!work[output.index].has_value())
				continue;
			values_[output.index] = std::move(work[output.index]);
			retained_.push_back(output.index);
		}
		return {};
	}
} // namespace almond::math::graph

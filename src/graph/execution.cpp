#include <algorithm>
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
		{
			cache_[index].published = false;
			discard(index);
		}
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
		for (auto i : invalidated_)
			cache_[i].invalidated = false;
		invalidated_.clear();
		if (!std::ranges::equal(outputs, request_))
		{
			auto selected = plan_.required(outputs);
			if (!selected)
				return std::unexpected(selected.error());
			request_.assign(outputs.begin(), outputs.end());
			selected_ = std::move(*selected);
		}
		auto rollback = [&]
		{
			for (auto i : selected_)
			{
				cache_[i].uses = 0;
				discard(i);
			}
		};
		try
		{
			auto result = execute(outputs);
			if (!result)
				rollback();
			return result;
		}
		catch (...)
		{
			rollback();
			throw;
		}
	}
	auto Execution::execute(std::span<const NodeId> outputs) -> std::expected<void, Failure>
	{
		auto steps = plan_.steps();
		retained_.reserve(outputs.size());
		for (auto output : outputs)
			++cache_[output.index].uses;
		// Pin every required cache hit until its last consumer, even across eviction.
		for (auto i : selected_ | std::views::reverse)
		{
			const auto& entry = cache_[i];
			if (!entry.uses)
				continue;
			if (entry.bytes)
			{
				++stats_.hits;
				touch(i);
				continue;
			}
			for (auto operand : steps[i].operands)
				++cache_[operand].uses;
		}
		for (auto i : selected_)
		{
			auto& slot = cache_[i];
			if (!slot.uses || values_[i].has_value())
				continue;
			const auto& step = steps[i];
			const auto& node = step.node;
			auto id = plan_.identity().id(i);
			if (node.kind == Kind::constant)
				values_[i] = node.constant;
			else if (node.kind == Kind::input)
			{
				if (!inputs_[i].has_value())
					return std::unexpected(Failure{Error::unbound, id});
				values_[i] = inputs_[i];
			}
			else
			{
				args_.clear();
				for (auto operand : step.operands)
					args_.push_back(&values_[operand]);
				++stats_.evaluations;
				++slot.evaluations;
				auto result = node.evaluate(args_);
				if (!result)
					return std::unexpected(Failure{result.error(), id});
				values_[i] = std::move(*result);
				if (budget_)
					save(i, values_[i]);
			}
			for (auto operand : step.operands)
				if (--cache_[operand].uses == 0)
					discard(operand);
		}
		for (auto output : outputs)
		{
			auto& slot = cache_[output.index];
			if (--slot.uses == 0)
			{
				slot.published = true;
				retained_.push_back(output.index);
			}
		}
		return {};
	}
} // namespace almond::math::graph

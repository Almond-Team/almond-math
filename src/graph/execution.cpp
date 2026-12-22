#include <algorithm>
#include <ranges>

#include "almond/math/graph/execution.hpp"

namespace almond::math::graph
{
	Execution::Execution(Plan plan)
		: plan_{std::move(plan)}, bindings_(plan_.data_->inputs.size()), cache_(plan_.steps().size()),
		  pools_(std::make_unique<internal::Pool[]>(plan_.data_->types.size())), values_(cache_.size())
	{
		for (std::size_t i = 0; i < plan_.data_->types.size(); ++i)
			pools_[i].configure(*plan_.data_->types[i]);
		if (plan_.data_->uniform_pool)
		{
			// Homogeneous plans need no per-step metadata during context creation.
			for (auto& slot : values_)
				slot.bind(pools_[0]);
			return;
		}
		for (std::size_t i = 0; i < cache_.size(); ++i)
		{
			const auto& step = plan_.steps()[i];
			if (step.pool != internal::none)
				values_[i].bind(pools_[step.pool]);
			else if (step.node.kind == Kind::constant)
				values_[i].refer(step.node.payload.get());
		}
	}

	Execution::~Execution()
	{
		if (!values_.empty())
			release();
	}

	auto Execution::operator=(Execution&& other) noexcept -> Execution&
	{
		if (this != &other)
		{
			// Release old slots while their pools still exist.
			std::destroy_at(this);
			std::construct_at(this, std::move(other));
		}
		return *this;
	}

	void Execution::release()
	{
		for (auto index : retained_)
		{
			cache_[index].published = false;
			discard(index);
		}
		retained_.clear();
	}

	auto Execution::run(std::span<const NodeId> outputs) -> std::expected<void, Failure>
	{
		release();
		for (std::size_t i = 0; i < bindings_.size(); ++i)
			if (bindings_[i].borrowed && !bindings_[i].version)
				invalidate(plan_.data_->inputs[i]);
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
		// run has already validated this request. A cached sole result needs no ancestor pass.
		if (outputs.size() == 1 && cache_[outputs.front().index].bytes)
		{
			const auto i = outputs.front().index;
			++stats_.hits;
			touch(i);
			cache_[i].published = true;
			retained_.push_back(i);
			return {};
		}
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
			if (!slot.uses || values_[i].address())
				continue;
			const auto& step = steps[i];
			const auto& node = step.node;
			auto id = plan_.identity().id(i);
			if (node.kind == Kind::input)
				return std::unexpected(Failure{Error::unbound, id});
			if (node.invoke)
			{
				++stats_.evaluations;
				++slot.evaluations;
				auto result = node.invoke(node.payload.get(), values_.data(), step.operands.data(), values_[i]);
				if (!result)
					return std::unexpected(Failure{result.error(), id});
			}
			if (step.owner != internal::none)
			{
				// Pin before releasing the regular use, including a view of another view.
				++cache_[step.owner].pins;
				if (node.kind != Kind::operation)
					values_[i].refer(values_[step.owner].address());
			}
			else if (budget_)
				save(i);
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

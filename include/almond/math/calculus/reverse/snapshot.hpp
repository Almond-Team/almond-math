#pragma once

#include <ranges>

#include "almond/math/calculus/checked.hpp"
#include "almond/math/graph/execution.hpp"

namespace almond::math::calculus::reverse
{
	template <typename T>
	struct Local
	{
		T value{};
		std::array<T, 2> partial{};
		std::optional<DerivativeError> issue{};
		bool stopped{};
	};
	struct Failure
	{
		DerivativeError reason;
		graph::NodeId node{};
		std::string operation{};
	};
	template <typename T>
	struct Pullback
	{
		std::vector<T> components;
		std::size_t operations{};
	};
	template <typename T>
	class Program;
	template <typename T>
	class Tape;

	template <typename T>
	class Snapshot
	{
	public:
		[[nodiscard]] auto values() const -> std::span<const T>
		{
			return values_;
		}
		[[nodiscard]] auto payload_bytes() const -> std::size_t
		{
			return local_.size() * sizeof(Local<T>) + values_.size() * sizeof(T);
		}
		[[nodiscard]] auto pullback(std::span<const T> seed, const Selection& selection = {}) const
			-> std::expected<Pullback<T>, Failure>
		{
			const auto& d = *data_;
			if (seed.size() != values_.size())
				return std::unexpected(Failure{DerivativeError::invalid_value, {}, "seed"});
			std::vector<bool> active(local_.size()), needed(local_.size());
			std::vector<std::size_t> selected;
			auto choose = [&](std::size_t i)
			{
				if (i >= d.inputs.size() || active[d.inputs[i].index])
					return false;
				selected.push_back(d.inputs[i].index);
				active[selected.back()] = true;
				return true;
			};
			if (selection.blocks.empty())
			{
				for (std::size_t i = 0; i < d.inputs.size(); ++i)
					choose(i);
			}
			else
				for (auto b : selection.blocks)
					if (b.first != 0 || b.count.value_or(1) != 1 || !choose(b.argument))
						return std::unexpected(Failure{DerivativeError::invalid_value, {}, "wrt"});
			const auto steps = d.plan.steps();
			for (auto i : d.order)
				if (!local_[i].stopped)
					for (auto j : steps[i].operands)
						if (active[j])
							active[i] = true;
			std::vector<T> adjoint(local_.size());
			for (std::size_t k = 0; k < seed.size(); ++k)
			{
				auto i = d.outputs[k].index;
				if (!std::isfinite(seed[k]))
					return std::unexpected(Failure{DerivativeError::non_finite, d.outputs[k], "seed"});
				adjoint[i] += seed[k];
				needed[i] = true;
			}
			Pullback<T> result;
			for (auto i : d.order | std::views::reverse)
			{
				if (!active[i] || !needed[i])
					continue;
				auto& local = local_[i];
				if (local.issue || !std::isfinite(adjoint[i]))
					return std::unexpected(Failure{local.issue.value_or(DerivativeError::non_finite),
					                               d.plan.identity().id(i), steps[i].node.name});
				const auto& args = steps[i].operands;
				if (!args.empty())
					++result.operations;
				for (std::size_t k = 0; k < args.size(); ++k)
				{
					auto j = args[k];
					if (!active[j])
						continue;
					needed[j] = true;
					adjoint[j] += adjoint[i] * local.partial[k];
				}
			}
			for (auto i : selected)
				result.components.push_back(adjoint[i]);
			return result;
		}
		[[nodiscard]] auto gradient(const Selection& selection = {}) const
		{
			return pullback(std::array{T{1}}, selection);
		}
		[[nodiscard]] auto jacobian(const Selection& selection = {}) const
			-> std::expected<std::vector<std::vector<T>>, Failure>
		{
			std::vector<std::vector<T>> rows;
			std::vector<T> seed(values_.size());
			for (auto& weight : seed)
			{
				weight = T{1};
				auto row = pullback(seed, selection);
				if (!row)
					return std::unexpected(row.error());
				rows.push_back(std::move(row->components));
				weight = T{};
			}
			return rows;
		}

	private:
		struct Data
		{
			graph::Plan plan;
			std::vector<graph::NodeId> inputs, outputs, retain;
			std::vector<std::size_t> order;
		};
		friend class Program<T>;
		explicit Snapshot(std::shared_ptr<const Data> data) : data_(std::move(data)), local_(data_->plan.steps().size())
		{}
		std::shared_ptr<const Data> data_;
		std::vector<Local<T>> local_;
		std::vector<T> values_;
	};

	template <typename T>
	class Program
	{
		using Data = typename Snapshot<T>::Data;

		friend class Tape<T>;
		Program(graph::Plan plan, std::vector<graph::NodeId> inputs, std::vector<graph::NodeId> outputs)
			: execution_(plan)
		{
			if (outputs.empty())
				throw std::invalid_argument("No outputs");
			auto order = plan.required(outputs).value();
			std::vector<graph::NodeId> retain;
			for (auto i : order)
				retain.push_back(plan.identity().id(i));
			data_ = std::make_shared<const Data>(
				Data{std::move(plan), std::move(inputs), std::move(outputs), std::move(retain), std::move(order)});
			bound_.resize(data_->inputs.size());
		}

	public:
		void set_budget(std::size_t bytes)
		{
			execution_.set_budget(bytes);
		}
		[[nodiscard]] auto statistics() const
		{
			return execution_.statistics();
		}
		[[nodiscard]] auto linearize(std::span<const T> point) -> std::expected<Snapshot<T>, Failure>
		{
			if (point.size() != bound_.size())
				return std::unexpected(Failure{DerivativeError::invalid_value, {}, "at"});
			for (std::size_t k = 0; k < point.size(); ++k)
			{
				auto id = data_->inputs[k];
				if (!std::isfinite(point[k]))
					return std::unexpected(Failure{DerivativeError::invalid_value, id, "input"});
				const auto& previous = bound_[k];
				if (previous && *previous == point[k] && std::signbit(*previous) == std::signbit(point[k]))
					continue;
				execution_.set(graph::Port<Local<T>>{id}, Local<T>{point[k]}).value();
				bound_[k] = point[k];
			}
			if (auto ok = execution_.run(data_->retain); !ok)
			{
				auto id = ok.error().node;
				return std::unexpected(
					Failure{DerivativeError::invalid_value, id, data_->plan.steps()[id.index].node.name});
			}
			Snapshot<T> result{data_};
			for (auto id : data_->retain)
				result.local_[id.index] = execution_.read(graph::Port<Local<T>>{id}).value();
			for (auto id : data_->outputs)
				result.values_.push_back(result.local_[id.index].value);
			return result;
		}

	private:
		graph::Execution execution_;
		std::shared_ptr<const Data> data_;
		std::vector<std::optional<T>> bound_;
	};
} // namespace almond::math::calculus::reverse

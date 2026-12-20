#pragma once

#include <ranges>

#include "almond/math/calculus/reverse/optimizer.hpp"

namespace almond::math::calculus::reverse::internal
{
	/// An independent executable snapshot of the requested subgraph.
	template <typename T>
	struct Schedule
	{
		using Named = typename Recording<T>::Named;
		OptimizationReport report;
		struct Contribution
		{
			std::size_t result, left, right;
		};
		graph::Identity identity;
		std::vector<Named> named;
		std::vector<std::size_t> outputs;
		std::vector<std::pair<std::size_t, T>> constants;
		std::vector<Instruction<T>> forward;
		std::vector<Contribution> backward;
		std::vector<std::size_t> fanout;
		std::vector<std::size_t> original;
		[[nodiscard]] auto node(std::size_t slot) const -> graph::NodeId
		{
			return identity.id(original[slot]);
		}
		std::size_t input_edges{};
		[[nodiscard]] auto name(std::size_t slot) const -> std::string
		{
			for (const auto& item : named)
				if (item.index == original[slot])
					return item.name;
			if (slot < fanout.size())
				return "input";
			auto base = fanout.size() + constants.size();
			if (slot < base)
				return "constant";
			switch (forward[slot - base].code)
			{
				case Code::add:
					return "add";
				case Code::subtract:
					return "subtract";
				case Code::multiply:
					return "multiply";
				case Code::divide:
					return "divide";
				case Code::negate:
					return "negate";
				case Code::stop:
					return "stop_gradient";
				default:
					throw std::logic_error("Missing operation name");
			}
		}
		Schedule(const Recording<T>& tape, std::vector<std::size_t> requested, Optimization optimization)
			: identity(tape.topology.identity()), outputs(std::move(requested))
		{
			if (outputs.empty())
				throw std::invalid_argument("No outputs");
			auto steps = tape.topology.nodes();
			auto [needed, operation_count] = tape.topology.required(outputs);
			std::vector<std::size_t> inputs;
			inputs.reserve(tape.input_count);
			constants.reserve(tape.literals.size());
			forward.reserve(operation_count);
			auto extra = tape.named.begin();
			for (std::size_t i = 0; i < steps.size(); ++i)
			{
				const auto& op = steps[i];
				const typename Rule<T>::Custom* fn = nullptr;
				if (extra != tape.named.end() && extra->index == i)
				{
					if (needed[i] || op.code == Code::input)
					{
						named.push_back(*extra);
						fn = extra->function.get();
					}
					++extra;
				}
				if (op.code == Code::input)
				{
					inputs.push_back(i);
				}
				else if (needed[i] && op.arity)
					forward.push_back({i, op.left, op.right, fn, op.code, op.arity == 2});
			}
			for (const auto& [value, port] : tape.literals)
				if (needed[port.node.index])
					constants.emplace_back(port.node.index, value);
			std::ranges::fill(needed, 0);
			fanout.reserve(inputs.size());
			report.recorded = forward.size();
			std::vector<std::size_t> redirects;
			if (optimization == Optimization::arithmetic)
				redirects = simplify(forward, constants, outputs, needed, report);
			std::vector<unsigned char> active(steps.size());
			std::vector<std::size_t> uses(steps.size());
			for (auto id : inputs)
				active[id] = 1;
			auto source = [&](std::size_t i)
			{
				return redirects.empty() ? i : redirects[i];
			};
			report.forward = forward.size();
			for (auto id : outputs)
				needed[id] = 1;
			for (auto& op : forward)
			{
				++uses[op.left];
				if (op.binary)
					++uses[op.right];
				active[op.result] = op.code != Code::stop && (active[op.left] || active[op.right]);
			}
			// Shared offsets can hide a high fan-out behind a single input edge.
			for (auto& op : forward | std::views::reverse)
				if (source(op.result) != op.result && uses[op.result] > 1)
					uses[op.left] += uses[op.result] - 1;
			for (auto input : inputs)
			{
				auto n = uses[input];
				fanout.push_back(n);
				input_edges += n;
			}
			// Skip passive paths and stop_gradient for the common all-input sweep.
			backward.reserve(forward.size() - report.bypassed_offsets);
			for (auto& op : forward | std::views::reverse)
			{
				if (!needed[op.result] || !active[op.result])
					continue;
				auto left = source(op.left), right = source(op.right);
				bool first = active[left] != 0, second = op.binary && active[right];
				backward.push_back(
					{op.result, first ? left : graph::internal::none, second ? right : graph::internal::none});
				if (first)
					needed[left] = 1;
				if (second)
					needed[right] = 1;
			}
			report.backward = backward.size();
			compact(uses, inputs);
		}

	private:
		// Elided instructions and unrelated branches require no per-snapshot storage.
		void compact(std::vector<std::size_t>& slots, std::span<const std::size_t> inputs)
		{
			original.reserve(inputs.size() + constants.size() + forward.size());
			auto assign = [&](std::size_t id)
			{
				slots[id] = original.size();
				original.push_back(id);
				return slots[id];
			};
			// The input prefix follows argument order, even for interleaved declarations.
			for (auto input : inputs)
				assign(input);
			for (auto& item : constants)
				item.first = assign(item.first);
			for (auto& op : forward)
			{
				op.left = slots[op.left];
				op.right = slots[op.right];
				op.result = assign(op.result);
			}
			for (auto& op : backward)
			{
				if (op.left != graph::internal::none)
					op.left = slots[op.left];
				if (op.right != graph::internal::none)
					op.right = slots[op.right];
				op.result = slots[op.result];
			}
			for (auto& output : outputs)
				output = slots[output];
		}
	};
} // namespace almond::math::calculus::reverse::internal

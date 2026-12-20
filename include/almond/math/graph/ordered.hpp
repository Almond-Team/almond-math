#pragma once

#include <stdexcept>

#include "almond/math/graph/node.hpp"

namespace almond::math::graph::internal
{
	/// Homogeneous recording for producers that always precede their consumers.
	/// Two ordered operand slots preserve duplicate edges without a separate relation allocation.
	template <typename Value, typename Opcode>
	class OrderedGraph
	{
	public:
		OrderedGraph() = default;
		OrderedGraph(const OrderedGraph&) = delete;
		auto operator=(const OrderedGraph&) -> OrderedGraph& = delete;
		struct Entry
		{
			std::size_t left{}, right{};
			Opcode code;
			unsigned char arity{};
		};

		void reserve(std::size_t count)
		{
			entries_.reserve(count);
		}
		[[nodiscard]] auto identity() const noexcept -> Identity
		{
			return identity_;
		}
		[[nodiscard]] auto nodes() const noexcept -> std::span<const Entry>
		{
			return entries_;
		}

		[[nodiscard]] auto index(const Port<Value>& port) const -> std::size_t
		{
			const auto id = port.node;
			if (id.owner != identity_.owner || id.generation != identity_.generation || id.index >= entries_.size())
				throw std::invalid_argument("Invalid recording port");
			return id.index;
		}

		[[nodiscard]] auto leaf(Opcode code) -> Port<Value>
		{
			return append({0, 0, code, 0});
		}
		[[nodiscard]] auto operation(Opcode code, const Port<Value>& operand) -> Port<Value>
		{
			auto i = index(operand);
			return append({i, i, code, 1});
		}
		[[nodiscard]] auto operation(Opcode code, const Port<Value>& left, const Port<Value>& right) -> Port<Value>
		{
			return append({index(left), index(right), code, 2});
		}

		struct Selection
		{
			std::vector<unsigned char> used;
			std::size_t operations{};
		};
		/// Topology is acyclic by construction. Select ancestors in reverse recording order.
		[[nodiscard]] auto required(std::span<const std::size_t> outputs) const -> Selection
		{
			Selection result;
			auto& used = result.used;
			used.resize(entries_.size());
			for (auto id : outputs)
				used.at(id) = 1;
			for (std::size_t i = entries_.size(); i-- > 0;)
			{
				const auto& op = entries_[i];
				if (used[i] && op.arity)
				{
					used[op.left] = used[op.right] = 1;
					++result.operations;
				}
			}
			return result;
		}

	private:
		auto append(Entry node) -> Port<Value>
		{
			const auto id = identity_.id(entries_.size());
			entries_.push_back(node);
			return {id};
		}
		Identity identity_;
		std::vector<Entry> entries_;
	};
} // namespace almond::math::graph::internal

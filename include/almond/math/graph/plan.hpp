#pragma once

#include <memory>
#include <memory_resource>

#include "almond/math/graph/node_builder.hpp"
#include "almond/math/graph/relation_builder.hpp"

namespace almond::math::graph
{
	struct Step
	{
		Node node;
		std::pmr::vector<std::size_t> operands, consumers;
		std::size_t pool = internal::none, owner = internal::none;
		std::size_t binding = internal::none;
	};
	class Plan
	{
	public:
		[[nodiscard]] auto identity() const noexcept -> Identity
		{
			return data_->identity;
		}
		[[nodiscard]] auto steps() const noexcept -> std::span<const Step>
		{
			return data_->steps;
		}
		[[nodiscard]] auto order() const noexcept -> std::span<const std::size_t>
		{
			return data_->order;
		}
		[[nodiscard]] auto required(std::span<const NodeId> outputs) const
			-> std::expected<std::vector<std::size_t>, Failure>;

	private:
		struct Data
		{
			Identity identity;
			// The immutable topology and its adjacency lists have the same lifetime.
			std::pmr::monotonic_buffer_resource edges{std::pmr::new_delete_resource()};
			std::vector<Step> steps;
			std::vector<const internal::TypeOps*> types;
			std::vector<std::size_t> inputs;
			std::vector<std::size_t> order;
			bool single_input_root{};
			bool uniform_pool = true;
		};
		explicit Plan(std::shared_ptr<const Data> data) : data_{std::move(data)} {}
		std::shared_ptr<const Data> data_;
		friend class Execution;
		friend auto finalize(const NodeBuilder&, const RelationBuilder&) -> std::expected<Plan, Failure>;
	};
	[[nodiscard]] auto finalize(const NodeBuilder& nodes, const RelationBuilder& edges) -> std::expected<Plan, Failure>;
} // namespace almond::math::graph

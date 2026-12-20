#pragma once

#include <array>

#include "almond/math/graph/plan.hpp"

namespace almond::math::graph
{
	class Execution
	{
	public:
		explicit Execution(Plan plan);
		[[nodiscard]] auto plan() const noexcept -> const Plan&
		{
			return plan_;
		}
		template <typename T>
		[[nodiscard]] auto set(Port<T> port, std::type_identity_t<T> value) -> std::expected<void, Failure>
		{
			constexpr bool borrowed = std::is_pointer_v<T> || requires { typename T::element_type; } ||
			                          requires(const T& t) { t.strides(); } || requires(const T& t) { t.soa(); };
			return bind(port.node, std::any{std::move(value)}, {{}, borrowed});
		}
		template <typename T>
		[[nodiscard]] auto set_borrowed(Port<T> port, std::type_identity_t<T> view, std::optional<Version> version = {})
			-> std::expected<void, Failure>
		{
			return bind(port.node, std::any{std::move(view)}, {version, true});
		}
		void set_budget(std::size_t bytes);
		void clear_cache();
		[[nodiscard]] auto statistics() const noexcept -> Statistics
		{
			return stats_;
		}
		[[nodiscard]] auto evaluations(NodeId id) const -> std::size_t
		{
			return plan_.identity().validate(id, cache_.size()) ? cache_[id.index].evaluations : 0;
		}
		/// Retain the requested outputs until the next run or input change.
		[[nodiscard]] auto run(std::span<const NodeId> outputs) -> std::expected<void, Failure>;
		template <typename T>
		[[nodiscard]] auto read(Port<T> port) const -> std::expected<T, Failure>
		{
			if (auto valid = plan_.identity().validate(port.node, values_.size()); !valid)
				return std::unexpected(valid.error());
			const auto& value = values_[port.node.index];
			if (!cache_[port.node.index].published)
				return std::unexpected(Failure{Error::unbound, port.node});
			if (auto p = std::any_cast<T>(&value))
				return *p;
			return std::unexpected(Failure{Error::type, port.node});
		}
		template <typename T>
		[[nodiscard]] auto evaluate(Port<T> port) -> std::expected<T, Failure>
		{
			if (auto ok = run(std::array{port.node}); !ok)
				return std::unexpected(ok.error());
			return read(port);
		}

	private:
		auto bind(NodeId port, std::any value, internal::Binding binding) -> std::expected<void, Failure>;
		void release();
		void invalidate(std::size_t root);
		void unlink(std::size_t index);
		void touch(std::size_t index);
		void drop(std::size_t index);
		void discard(std::size_t index);
		auto execute(std::span<const NodeId> outputs) -> std::expected<void, Failure>;
		void trim(std::size_t bytes);
		void save(std::size_t index, const std::any& value);
		Plan plan_;
		Statistics stats_;
		std::size_t budget_{};
		std::size_t oldest_ = internal::none, newest_ = internal::none;
		std::vector<internal::Binding> bindings_;
		std::vector<internal::Entry> cache_;
		std::vector<std::any> inputs_, values_;
		std::vector<std::size_t> retained_, invalidated_, selected_;
		std::vector<NodeId> request_;
		std::vector<const std::any*> args_;
	};
} // namespace almond::math::graph

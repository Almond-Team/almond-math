#pragma once

#include <array>

#include "almond/math/graph/plan.hpp"

namespace almond::math::graph
{
	class Execution
	{
	public:
		explicit Execution(Plan plan);
		Execution(Execution&&) noexcept = default;
		~Execution();
		auto operator=(Execution&& other) noexcept -> Execution&;
		[[nodiscard]] auto plan() const noexcept -> const Plan&
		{
			return plan_;
		}
		template <typename T>
		[[nodiscard]] auto set(Port<T> port, std::type_identity_t<T> value) -> std::expected<void, Failure>
		{
			return bind(port, std::move(value), {{}, borrowed_value<T>});
		}
		template <typename T>
		[[nodiscard]] auto set_borrowed(Port<T> port, std::type_identity_t<T> view, std::optional<Version> version = {})
			-> std::expected<void, Failure>
		{
			return bind(port, std::move(view), {version, true});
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
		template <class T>
		[[nodiscard]] auto read_ref(Port<T> port) const& -> std::expected<std::reference_wrapper<const T>, Failure>
		{
			if (auto valid = check(port); !valid)
				return std::unexpected(valid.error());
			if (!cache_[port.node.index].published)
				return std::unexpected(Failure{Error::unbound, port.node});
			return std::cref(values_[port.node.index].template get<T>());
		}
		template <class T>
		auto read_ref(Port<T>) const&& -> std::expected<std::reference_wrapper<const T>, Failure> = delete;
		template <class T>
		[[nodiscard]] auto read(Port<T> port) const -> std::expected<T, Failure>
		{
			auto ref = read_ref(port);
			if (!ref)
				return std::unexpected(ref.error());
			return ref->get();
		}
		template <class T>
		[[nodiscard]] auto evaluate(Port<T> port) -> std::expected<T, Failure>
		{
			if (auto valid = check(port); !valid)
				return std::unexpected(valid.error());
			if (auto ok = run(std::array{port.node}); !ok)
				return std::unexpected(ok.error());
			return values_[port.node.index].template get<T>();
		}

	private:
		template <class T>
		auto check(Port<T> port) const -> std::expected<void, Failure>
		{
			if (auto valid = plan_.identity().validate(port.node, cache_.size()); !valid)
				return valid;
			if (plan_.steps()[port.node.index].node.result.type != typeid(T))
				return std::unexpected(Failure{Error::type, port.node});
			return {};
		}
		template <class T>
		auto bind(Port<T> port, std::type_identity_t<T>&& value, internal::Binding binding)
			-> std::expected<void, Failure>
		{
			if (auto valid = check(port); !valid)
				return valid;
			const auto i = port.node.index;
			const auto& step = plan_.steps()[i];
			if (step.node.kind != Kind::input)
				return std::unexpected(Failure{Error::type, port.node});
			internal::Slot replacement;
			replacement.bind(pools_[step.pool]);
			replacement.construct<T>(
				[&]() -> T&&
				{
					return std::move(value);
				});
			release();
			auto& previous = bindings_[step.binding];
			if (!binding.version || previous.version != binding.version)
				invalidate(i);
			previous = binding;
			values_[i].swap(replacement);
			return {};
		}
		void release();
		void invalidate(std::size_t root);
		void unlink(std::size_t index);
		void touch(std::size_t index);
		void drop(std::size_t index);
		void release_cached(std::size_t index);
		void discard(std::size_t index);
		auto execute(std::span<const NodeId> outputs) -> std::expected<void, Failure>;
		void trim(std::size_t bytes);
		void save(std::size_t index);
		Plan plan_;
		Statistics stats_;
		std::size_t budget_{};
		std::size_t oldest_ = internal::none, newest_ = internal::none;
		std::vector<internal::Binding> bindings_;
		std::vector<internal::Entry> cache_;
		// Slots must destroy their objects before the pools release their pages.
		std::unique_ptr<internal::Pool[]> pools_;
		std::vector<internal::Slot> values_;
		std::vector<std::size_t> retained_, invalidated_, selected_;
		std::vector<NodeId> request_;
	};
} // namespace almond::math::graph

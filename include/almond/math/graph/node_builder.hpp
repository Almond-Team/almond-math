#pragma once

#include <array>
#include <concepts>
#include <memory_resource>
#include <type_traits>
#include <utility>

#include "almond/math/graph/node.hpp"

namespace almond::math::graph
{
	template <typename F, typename R, typename... Inputs>
	concept OperationFor = std::invocable<const F&, const Inputs&...> &&
	                       (std::same_as<std::invoke_result_t<const F&, const Inputs&...>, R> ||
	                        std::same_as<std::invoke_result_t<const F&, const Inputs&...>, std::expected<R, Error>>);

	class NodeBuilder
	{
	public:
		NodeBuilder() = default;
		NodeBuilder(const NodeBuilder&) = delete;
		auto operator=(const NodeBuilder&) -> NodeBuilder& = delete;

		void reset()
		{
			nodes_.clear();
			captures_.reset();
			++identity_.generation;
		}
		[[nodiscard]] auto identity() const noexcept -> Identity
		{
			return identity_;
		}
		[[nodiscard]] auto nodes() const& noexcept -> std::span<const Node>
		{
			return nodes_;
		}

		template <typename T>
		[[nodiscard]] auto input(std::string name) -> Port<T>
		{
			return add<T>({Kind::input, std::move(name), describe<T>(), {}, &internal::type_ops<T>});
		}
		template <class T>
		requires(!borrowed_value<T>)
		[[nodiscard]] auto constant(std::string name, T value) -> Port<T>
		{
			return add<T>({Kind::constant,
			               std::move(name),
			               describe<T>(),
			               {},
			               &internal::type_ops<T>,
			               std::make_shared<const T>(std::move(value))});
		}
		template <class T>
		[[nodiscard]] auto output(std::string name) -> Port<T>
		{
			return add<T>(
				{Kind::output, std::move(name), describe<T>(), signature<T>(), &internal::type_ops<T>, {}, nullptr, 0});
		}

		template <class T, class Predicate>
		[[nodiscard]] auto guard(Predicate accepted) -> Port<T>
		{
			auto check = [](const void* ctx, const internal::Slot* slots, const std::size_t* args,
			                internal::Slot&) -> std::expected<void, Error>
			{
				if (!std::invoke(*static_cast<const Predicate*>(ctx), slots[args[0]].get<T>()))
					return std::unexpected(Error::record_again);
				return {};
			};
			return add<T>({Kind::guard, "guard", describe<T>(), signature<T>(), &internal::type_ops<T>,
			               capture(std::move(accepted)), check, 0});
		}
		template <typename Result, typename... Inputs, typename F>
		requires OperationFor<F, Result, Inputs...>
		[[nodiscard]] auto typed_operation(std::string name, F function) -> Operation<Result, Inputs...>
		{
			return {operation<Result, Inputs...>(std::move(name), std::move(function))};
		}

		template <class R, class... Inputs, class F>
		requires OperationFor<F, R, Inputs...>
		[[nodiscard]] auto operation(std::string name, F function) -> Port<R>
		{
			return make<R, Inputs...>(std::move(name), std::move(function), internal::none);
		}
		template <class R, class... Inputs, class F>
		requires OperationFor<F, R, Inputs...> && borrowed_value<R>
		[[nodiscard]] auto borrowed_operation(std::string name, std::size_t owner, F function) -> Port<R>
		{
			return make<R, Inputs...>(std::move(name), std::move(function), owner);
		}

	private:
		template <class F>
		auto capture(F&& function) -> std::shared_ptr<const void>
		{
			// Stateless handlers need no control block. Small trivial captures share
			// pages whose lifetime extends to the last plan made by this builder.
			if constexpr (std::is_empty_v<F> && std::is_trivially_default_constructible_v<F> &&
			              std::is_trivially_destructible_v<F>)
			{
				static const F singleton{};
				return std::shared_ptr<const void>{std::shared_ptr<const void>{}, &singleton};
			}
			else if constexpr (std::is_trivially_destructible_v<F> && sizeof(F) <= 64)
			{
				if (!captures_)
					captures_ = std::make_shared<std::pmr::monotonic_buffer_resource>();
				auto* ptr = captures_->allocate(sizeof(F), alignof(F));
				return std::shared_ptr<const void>{captures_, ::new (ptr) F(std::move(function))};
			}
			else
				return std::make_shared<const F>(std::move(function));
		}
		template <class... Inputs>
		static auto signature() -> std::span<const Descriptor>
		{
			static const std::array<Descriptor, sizeof...(Inputs)> descriptors{describe<Inputs>()...};
			return descriptors;
		}
		template <class T>
		auto add(Node node) -> Port<T>
		{
			nodes_.push_back(std::move(node));
			return {identity_.id(nodes_.size() - 1)};
		}
		template <class R, class... Inputs, class F>
		auto make(std::string name, F function, std::size_t owner) -> Port<R>
		{
			// The erased call boundary is crossed once, after finalize checked every operand.
			auto call = [](const void* ctx, const internal::Slot* slots, const std::size_t* args,
			               internal::Slot& result) -> std::expected<void, Error>
			{
				const auto& fn = *static_cast<const F*>(ctx);
				auto compute = [&]<std::size_t... I>(std::index_sequence<I...>)
				{
					return std::invoke(fn, slots[args[I]].get<Inputs>()...);
				};
				using Indices = std::index_sequence_for<Inputs...>;
				if constexpr (std::same_as<decltype(compute(Indices{})), R>)
				{
					result.construct<R>(
						[&]
						{
							return compute(Indices{});
						});
				}
				else
				{
					auto value = compute(Indices{});
					if (!value)
						return std::unexpected(value.error());
					result.construct<R>(
						[&]() -> R&&
						{
							return std::move(*value);
						});
				}
				return {};
			};
			return add<R>({Kind::operation, std::move(name), describe<R>(), signature<Inputs...>(),
			               &internal::type_ops<R>, capture(std::move(function)), call, owner, borrowed_value<R>});
		}
		Identity identity_;
		std::shared_ptr<std::pmr::monotonic_buffer_resource> captures_;
		std::vector<Node> nodes_;
	};
} // namespace almond::math::graph

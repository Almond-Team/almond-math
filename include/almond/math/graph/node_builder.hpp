#pragma once

#include <array>
#include <concepts>
#include <type_traits>
#include <utility>

#include "almond/math/graph/node.hpp"

namespace almond::math::graph
{
	class NodeBuilder
	{
	public:
		NodeBuilder() = default;
		NodeBuilder(const NodeBuilder&) = delete;
		auto operator=(const NodeBuilder&) -> NodeBuilder& = delete;

		void reset()
		{
			nodes_.clear();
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
			return add<T>({Kind::input, std::move(name), describe<T>(), {}, {}, {}});
		}

		template <typename T>
		[[nodiscard]] auto constant(std::string name, T value) -> Port<T>
		{
			return add<T>({Kind::constant, std::move(name), describe<T>(), {}, {}, std::move(value)});
		}

		template <typename T>
		[[nodiscard]] auto output(std::string name) -> Port<T>
		{
			return add<T>({Kind::output,
			               std::move(name),
			               describe<T>(),
			               signature<T>(),
			               [](Arguments args)
			               {
							   return *args.front();
						   },
			               {}});
		}

		template <typename Result, typename... Inputs, typename F>
		[[nodiscard]] auto operation(std::string name, F function) -> Port<Result>
		{
			auto call = [fn = std::move(function)](Arguments args) -> std::expected<std::any, Error>
			{
				return invoke<Result, Inputs...>(fn, args, std::index_sequence_for<Inputs...>{});
			};
			return add<Result>(
				{Kind::operation, std::move(name), describe<Result>(), signature<Inputs...>(), std::move(call), {}});
		}

	private:
		// Port descriptors are immutable and identical for every instance of the same signature.
		template <typename... Inputs>
		static auto signature() -> std::span<const Descriptor>
		{
			static const std::array<Descriptor, sizeof...(Inputs)> descriptors{describe<Inputs>()...};
			return descriptors;
		}
		template <typename T>
		auto add(Node node) -> Port<T>
		{
			node.measure = [](const std::any& v)
			{
				return CacheBytes<T>::measure(std::any_cast<const T&>(v));
			};
			nodes_.push_back(std::move(node));
			return {identity_.id(nodes_.size() - 1)};
		}
		template <typename Result, typename... Inputs, typename F, std::size_t... I>
		static auto invoke(const F& fn, Arguments args, std::index_sequence<I...>) -> std::expected<std::any, Error>
		{
			if (args.size() != sizeof...(Inputs))
				return std::unexpected(Error::missing);
			if (!((args[I] && std::any_cast<Inputs>(args[I])) && ...))
				return std::unexpected(Error::type);
			auto value = std::invoke(fn, std::any_cast<const Inputs&>(*args[I])...);
			if constexpr (std::same_as<decltype(value), std::expected<Result, Error>>)
			{
				if (!value)
					return std::unexpected(value.error());
				return std::any{std::move(*value)};
			}
			else
			{
				static_assert(std::same_as<decltype(value), Result>);
				return std::any{std::move(value)};
			}
		}
		Identity identity_;
		std::vector<Node> nodes_;
	};
} // namespace almond::math::graph

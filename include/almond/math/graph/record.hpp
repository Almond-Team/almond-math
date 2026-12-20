#pragma once

#include <tuple>

#include "almond/math/graph/plan.hpp"

namespace almond::math::graph
{
	class Recorder
	{
	public:
		template <typename T>
		[[nodiscard]] auto input(std::string name) -> Port<T>
		{
			return nodes_.input<T>(std::move(name));
		}
		template <typename T>
		[[nodiscard]] auto constant(std::string name, T value) -> Port<T>
		{
			return nodes_.constant(std::move(name), std::move(value));
		}

		template <typename Result, typename F, typename... T>
		[[nodiscard]] auto apply(std::string name, F function, Port<T>... arguments) -> Port<Result>
		{
			auto result = nodes_.operation<Result, T...>(std::move(name), std::move(function));
			std::size_t slot = 0;
			(requests_.connect(arguments, result, slot++), ...);
			return result;
		}
		/// All users of a specialized path must consume this checked port.
		template <typename T, typename Predicate>
		[[nodiscard]] auto guard(Port<T> input, Predicate accepted) -> Port<T>
		{
			return apply<T>(
				"guard",
				[check = std::move(accepted)](const T& v) -> std::expected<T, Error>
				{
					if (!std::invoke(check, v))
						return std::unexpected(Error::record_again);
					return v;
				},
				input);
		}
		template <typename T>
		[[nodiscard]] auto output(std::string name, Port<T> value) -> Port<T>
		{
			auto port = nodes_.output<T>(std::move(name));
			requests_.connect(value, port);
			return port;
		}
		[[nodiscard]] auto finish() const -> std::expected<Plan, Failure>
		{
			return finalize(nodes_, requests_);
		}

	private:
		NodeBuilder nodes_;
		RelationBuilder requests_;
	};

	template <typename Handles>
	struct Recording
	{
		Plan plan;
		Handles ports;
	};

	/// The callback returns the input and output ports needed for later requests.
	template <typename F>
	[[nodiscard]] auto record(F&& build) -> std::expected<Recording<std::invoke_result_t<F, Recorder&>>, Failure>
	{
		Recorder recorder;
		auto handles = std::invoke(std::forward<F>(build), recorder);
		auto plan = recorder.finish();
		if (!plan)
			return std::unexpected(plan.error());
		return Recording<std::invoke_result_t<F, Recorder&>>{std::move(*plan), std::move(handles)};
	}
} // namespace almond::math::graph

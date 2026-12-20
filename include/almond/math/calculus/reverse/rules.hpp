#pragma once

#include <functional>
#include <memory>

#include "almond/math/calculus/checked.hpp"
#include "almond/math/graph/ordered.hpp"

namespace almond::math::calculus::reverse
{
	template <typename T>
	struct Local
	{
		T value{};
		std::array<T, 2> partial{};
		std::optional<DerivativeError> issue{};
	};

	namespace internal
	{
		enum class Code : unsigned char
		{
			add,
			subtract,
			multiply,
			divide,
			negate,
			stop,
			custom,
			input,
			constant
		};

		template <typename T>
		struct Rule
		{
			using Custom = std::function<Local<T>(T, T)>;

			static auto evaluate(Code op, const Custom* function, T x, T y) -> Local<T>
			{
				switch (op)
				{
					case Code::add:
						return {x + y, {1, 1}};
					case Code::subtract:
						return {x - y, {1, -1}};
					case Code::multiply:
						return {x * y, {y, x}};
					case Code::divide:
						{
							const T q = x / y;
							return {q, {T{1} / y, -q / y}};
						}
					case Code::negate:
						return {-x, {-1, 0}};
					case Code::stop:
						return {x};
					case Code::custom:
						return (*function)(x, y);
					case Code::input:
					case Code::constant:
						std::unreachable();
				}
				std::unreachable();
			}
		};
		template <typename T>
		struct Recording
		{
			using Port = graph::Port<Local<T>>;
			struct Named
			{
				std::size_t index;
				std::string name;
				std::shared_ptr<const typename Rule<T>::Custom> function;
			};
			graph::internal::OrderedGraph<Local<T>, Code> topology;
			std::vector<std::pair<T, Port>> literals;
			std::vector<Named> named;
			std::size_t input_count{};
		};
	} // namespace internal
} // namespace almond::math::calculus::reverse

#pragma once

#include "almond/math/calculus/reverse/snapshot.hpp"
#include "almond/math/graph/record.hpp"

namespace almond::math::calculus::reverse
{
	/// Non-owning recording handle. Programs and snapshots own their data.
	template <typename T>
	struct Variable
	{
		Tape<T>* tape;
		graph::Port<Local<T>> port;
		friend auto operator+(Variable x, Variable y)
		{
			return x.tape->apply(
				"add",
				[](auto a, auto b)
				{
					return a + b;
				},
				x, y);
		}
		friend auto operator-(Variable x, Variable y)
		{
			return x.tape->apply(
				"subtract",
				[](auto a, auto b)
				{
					return a - b;
				},
				x, y);
		}
		friend auto operator*(Variable x, Variable y)
		{
			return x.tape->apply(
				"multiply",
				[](auto a, auto b)
				{
					return a * b;
				},
				x, y);
		}
		friend auto operator/(Variable x, Variable y)
		{
			return x.tape->apply(
				"divide",
				[](auto a, auto b)
				{
					return a / b;
				},
				x, y);
		}
		friend auto operator-(Variable x)
		{
			return x.tape->apply(
				"negate",
				[](auto a)
				{
					return -a;
				},
				x);
		}
		friend auto operator*(Variable x, T y)
		{
			return x * x.tape->constant(y);
		}
		friend auto operator*(T y, Variable x)
		{
			return x * y;
		}
		friend auto operator+(Variable x, T y)
		{
			return x + x.tape->constant(y);
		}
		friend auto operator-(Variable x, T y)
		{
			return x - x.tape->constant(y);
		}
		friend auto operator/(Variable x, T y)
		{
			return x / x.tape->constant(y);
		}
		friend auto sin(Variable x)
		{
			return x.tape->apply(
				"sin",
				[](auto a)
				{
					return numbers::sin(a);
				},
				x);
		}
		friend auto cos(Variable x)
		{
			return x.tape->apply(
				"cos",
				[](auto a)
				{
					return numbers::cos(a);
				},
				x);
		}
		friend auto exp(Variable x)
		{
			return x.tape->apply(
				"exp",
				[](auto a)
				{
					return numbers::exp(a);
				},
				x);
		}
		friend auto log(Variable x)
		{
			return x.tape->primitive("log", Primitive::log, x, x);
		}
		friend auto sqrt(Variable x)
		{
			return x.tape->primitive("sqrt", Primitive::square_root, x, x);
		}
		friend auto abs(Variable x)
		{
			return x.tape->primitive("abs", Primitive::absolute, x, x);
		}
		friend auto stop_gradient(Variable x)
		{
			return x.tape->stop(x);
		}
	};
	template <typename T>
	class Tape
	{
		using V = Variable<T>;
		using L = Local<T>;
		using D = numbers::Dual<T>;

	public:
		Tape() = default;
		Tape(const Tape&) = delete;
		auto operator=(const Tape&) -> Tape& = delete;
		[[nodiscard]] auto input(std::string name = "input") -> V
		{
			auto port = recorder_.input<L>(std::move(name));
			inputs_.push_back(port.node);
			return {this, port};
		}
		[[nodiscard]] auto constant(T value) -> V
		{
			if (!std::isfinite(value))
				throw std::invalid_argument("Non-finite constant");
			return {this, recorder_.constant<L>("constant", L{value})};
		}
		template <typename F>
		[[nodiscard]] auto apply(std::string name, F function, V x) -> V
		{
			return node(
				std::move(name),
				[function](T a)
				{
					auto r = function(D{a, 1});
					return L{r.real, {r.imaginary}};
				},
				x);
		}
		template <typename F>
		[[nodiscard]] auto apply(std::string name, F function, V x, V y) -> V
		{
			return node(
				std::move(name),
				[function](T a, T b)
				{
					auto r = function(D{a, 1}, D{b, 0});
					auto s = function(D{a, 0}, D{b, 1});
					return L{r.real, {r.imaginary, s.imaginary}};
				},
				x, y);
		}
		[[nodiscard]] auto stop(V x) -> V
		{
			return node(
				"stop_gradient",
				[](T a)
				{
					return L{a, {}, {}, true};
				},
				x);
		}
		template <typename F>
		[[nodiscard]] auto primal_only(std::string name, F function, V x) -> V
		{
			return node(
				std::move(name),
				[function](T a)
				{
					return L{function(a), {}, DerivativeError::missing_rule};
				},
				x);
		}
		[[nodiscard]] auto primitive(std::string name, Primitive op, V x, V y, T lower = {}, T upper = T{1},
		                             bool mask = true) -> V
		{
			return node(
				std::move(name),
				[=](T a, T b)
				{
					auto r = checked<T>(op, D{a, 1}, D{b, 0}, lower, upper, mask);
					auto s = checked<T>(op, D{a, 0}, D{b, 1}, lower, upper, mask);
					return L{r.value.value_or(std::numeric_limits<T>::quiet_NaN()),
					         {r.derivative.value_or(0), s.derivative.value_or(0)},
					         r.error ? r.error : s.error};
				},
				x, y);
		}
		[[nodiscard]] auto freeze(std::span<const V> outputs) const -> Program<T>
		{
			std::vector<graph::NodeId> ids;
			for (auto v : outputs)
			{
				validate(v);
				ids.push_back(v.port.node);
			}
			return {recorder_.finish().value(), inputs_, std::move(ids)};
		}
		[[nodiscard]] auto freeze(std::initializer_list<V> outputs) const -> Program<T>
		{
			return freeze(std::span<const V>{outputs});
		}

	private:
		void validate(V v) const
		{
			if (v.tape != this)
				throw std::invalid_argument("Different tapes");
		}
		template <typename F, typename... X>
		auto node(std::string name, F function, X... x) -> V
		{
			(validate(x), ...);
			auto port = recorder_.apply<L>(
				std::move(name),
				[function](const auto&... args) -> std::expected<L, graph::Error>
				{
					auto r = function(args.value...);
					if (!std::isfinite(r.value))
						return std::unexpected(graph::Error::domain);
					return r;
				},
				x.port...);
			return {this, port};
		}
		graph::Recorder recorder_;
		std::vector<graph::NodeId> inputs_;
	};
} // namespace almond::math::calculus::reverse

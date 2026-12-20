#pragma once

#include "almond/math/calculus/reverse/snapshot.hpp"

namespace almond::math::calculus::reverse
{
	/// Non-owning recording handle. Programs and snapshots own their data.
	template <typename T>
	struct Variable
	{
		Tape<T>* tape;
		graph::Port<Local<T>> port;

	private:
		template <typename... Other>
		static auto arithmetic(internal::Code code, const Variable& x, const Other&... other)
		{
			return x.tape->arithmetic(code, x, other...);
		}

	public:
		friend auto operator+(const Variable& x, const Variable& y)
		{
			return arithmetic(internal::Code::add, x, y);
		}
		friend auto operator-(const Variable& x, const Variable& y)
		{
			return arithmetic(internal::Code::subtract, x, y);
		}
		friend auto operator*(const Variable& x, const Variable& y)
		{
			return arithmetic(internal::Code::multiply, x, y);
		}
		friend auto operator/(const Variable& x, const Variable& y)
		{
			return arithmetic(internal::Code::divide, x, y);
		}
		friend auto operator-(const Variable& x)
		{
			return arithmetic(internal::Code::negate, x);
		}
		friend auto operator*(const Variable& x, T y)
		{
			return x * x.tape->constant(y);
		}
		friend auto operator*(T y, const Variable& x)
		{
			return x * y;
		}
		friend auto operator+(const Variable& x, T y)
		{
			return x + x.tape->constant(y);
		}
		friend auto operator-(const Variable& x, T y)
		{
			return x - x.tape->constant(y);
		}
		friend auto operator/(const Variable& x, T y)
		{
			return x / x.tape->constant(y);
		}
		friend auto sin(const Variable& x)
		{
			return x.tape->apply(
				"sin",
				[](auto a)
				{
					return numbers::sin(a);
				},
				x);
		}
		friend auto cos(const Variable& x)
		{
			return x.tape->apply(
				"cos",
				[](auto a)
				{
					return numbers::cos(a);
				},
				x);
		}
		friend auto exp(const Variable& x)
		{
			return x.tape->apply(
				"exp",
				[](auto a)
				{
					return numbers::exp(a);
				},
				x);
		}
		friend auto log(const Variable& x)
		{
			return x.tape->primitive("log", Primitive::log, x, x);
		}
		friend auto sqrt(const Variable& x)
		{
			return x.tape->primitive("sqrt", Primitive::square_root, x, x);
		}
		friend auto abs(const Variable& x)
		{
			return x.tape->primitive("abs", Primitive::absolute, x, x);
		}
		friend auto stop_gradient(const Variable& x)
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
		/// Optional capacity hint for a new recording with a known approximate shape.
		void reserve(std::size_t nodes)
		{
			recording_.topology.reserve(nodes);
		}
		[[nodiscard]] auto size() const noexcept -> std::size_t
		{
			return recording_.topology.nodes().size();
		}
		[[nodiscard]] auto input() -> V
		{
			auto port = recording_.topology.leaf(internal::Code::input);
			++recording_.input_count;
			return {this, port};
		}
		[[nodiscard]] auto input(std::string name) -> V
		{
			auto result = input();
			if (name != "input")
				recording_.named.push_back({result.port.node.index, std::move(name), {}});
			return result;
		}
		[[nodiscard]] auto constant(T value) -> V
		{
			if (!std::isfinite(value))
				throw std::invalid_argument("Non-finite constant");
			// A bounded dictionary keeps repeated literals cheap without scanning all recorded constants.
			auto& literals = recording_.literals;
			for (std::size_t i = 0; i < std::min<std::size_t>(literals.size(), 16); ++i)
			{
				const auto& [number, port] = literals[i];
				if (number == value && std::signbit(number) == std::signbit(value))
					return {this, port};
			}
			auto port = recording_.topology.leaf(internal::Code::constant);
			literals.emplace_back(value, port);
			return {this, port};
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
			return arithmetic(internal::Code::stop, x);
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
		[[nodiscard]] auto freeze(std::span<const V> outputs,
		                          Optimization optimization = Optimization::arithmetic) const -> Program<T>
		{
			std::vector<std::size_t> ids;
			ids.reserve(outputs.size());
			for (const auto& v : outputs)
			{
				validate(v);
				ids.push_back(recording_.topology.index(v.port));
			}
			return {recording_, std::move(ids), optimization};
		}
		[[nodiscard]] auto freeze(std::initializer_list<V> outputs,
		                          Optimization optimization = Optimization::arithmetic) const -> Program<T>
		{
			return freeze(std::span<const V>{outputs}, optimization);
		}

	private:
		void validate(const V& v) const
		{
			if (v.tape != this)
				throw std::invalid_argument("Different tapes");
		}
		template <typename F, typename... X>
		auto node(std::string name, F function, X... x) -> V
		{
			(validate(x), ...);
			auto fn_ptr = std::make_shared<const typename internal::Rule<T>::Custom>(
				[fn = std::move(function)](T a, T b)
				{
					if constexpr (sizeof...(X) == 1)
						return fn(a);
					else
						return fn(a, b);
				});
			auto port = recording_.topology.operation(internal::Code::custom, x.port...);
			recording_.named.push_back({port.node.index, std::move(name), std::move(fn_ptr)});
			return {this, port};
		}
		friend struct Variable<T>;
		template <typename... X>
		auto arithmetic(internal::Code code, const X&... args) -> V
		{
			(validate(args), ...);
			return {this, recording_.topology.operation(code, args.port...)};
		}
		internal::Recording<T> recording_;
	};
} // namespace almond::math::calculus::reverse

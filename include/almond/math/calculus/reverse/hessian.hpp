#pragma once

#include "almond/math/calculus/higher.hpp"
#include "almond/math/calculus/reverse.hpp"

namespace almond::math::calculus::reverse
{
	template <typename T>
	using Directional = numbers::Extension<Variable<T>, 0>;
	template <typename T>
	auto operator/(const Directional<T>& a, const Directional<T>& b) -> Directional<T>
	{
		auto q = a.real / b.real;
		return {q, (a.imaginary - q * b.imaginary) / b.real};
	}
	template <typename T>
	auto operator-(const Directional<T>& x, T v) -> Directional<T>
	{
		return {x.real - v, x.imaginary};
	}
	template <typename T>
	auto operator*(const Directional<T>& x, T v) -> Directional<T>
	{
		return {x.real * v, x.imaginary * v};
	}
	template <typename T>
	auto sin(const Directional<T>& a) -> Directional<T>
	{
		return {sin(a.real), cos(a.real) * a.imaginary};
	}
	template <typename T>
	auto cos(const Directional<T>& a) -> Directional<T>
	{
		return {cos(a.real), -sin(a.real) * a.imaginary};
	}
	template <typename T>
	auto exp(const Directional<T>& a) -> Directional<T>
	{
		auto y = exp(a.real);
		return {y, y * a.imaginary};
	}
	template <typename T>
	auto log(const Directional<T>& a) -> Directional<T>
	{
		return {log(a.real), a.imaginary / a.real};
	}
	template <typename T>
	auto sqrt(const Directional<T>& a) -> Directional<T>
	{
		auto y = sqrt(a.real);
		return {y, a.imaginary / (y + y)};
	}
	/// Record the scalar directional derivative. Direction coefficients are constants.
	template <typename F, detail::SupportedCoefficient... X>
	requires(sizeof...(X) > 0)
	auto hvp(F&& f, const Arguments<X...>& p, const Direction<X...>& v, const Selection& selection = {})
	{
		using T = std::tuple_element_t<0, std::tuple<X...>>;
		static_assert((std::same_as<X, T> && ...));
		Tape<T> t;
		std::array<Directional<T>, sizeof...(X)> args;
		auto direction = ad::flatten(v);
		for (std::size_t i = 0; i < args.size(); ++i)
			args[i] = Directional<T>{t.input(), t.constant(direction[i])};
		auto output = std::apply(f, args);
		auto program = t.freeze({output.imaginary});
		auto snapshot = program.linearize(ad::flatten(Direction<X...>{p.values}));
		using Result = std::expected<Pullback<T>, Failure>;
		if (!snapshot)
			return Result{std::unexpected(snapshot.error())};
		return snapshot->gradient(selection);
	}
} // namespace almond::math::calculus::reverse

#pragma once

#include "almond/math/calculus/linearization.hpp"
#include "almond/math/calculus/reverse.hpp"

namespace almond::math::calculus::reverse
{
	/// Use logical indices for both the coefficient ports and the dual weights.
	template <typename Space, detail::SupportedCoefficient T, typename Build>
	auto element_pullback(Build build, const Element<Space, T>& point, const TensorCovector<Space, T>& seed)
		-> std::expected<TensorCovector<Space, T>, Failure>
	{
		constexpr auto count = space_traits<Space>::dimension;
		Tape<T> tape;
		std::array<Variable<T>, count> ports{};
		std::array<T, count> inputs{}, weights{};
		for (std::size_t i = 0; i < count; ++i)
		{
			ports[i] = tape.input();
			inputs[i] = ad::entry(point, i);
			weights[i] = ad::entry(seed.coefficients, i);
		}
		auto outputs = build(tape, ports);
		static_assert(std::same_as<decltype(ports), decltype(outputs)>);
		auto snapshot = tape.freeze(outputs).linearize(inputs);
		if (!snapshot)
			return std::unexpected(snapshot.error());
		auto pulled = snapshot->pullback(weights);
		if (!pulled)
			return std::unexpected(pulled.error());
		return TensorCovector<Space, T>{ad::map(point,
		                                        [&](T, std::size_t i)
		                                        {
													return pulled->components.at(i);
												})};
	}
	template <typename F, typename Space, detail::SupportedCoefficient T>
	auto component_pullback(F f, const Element<Space, T>& point, const TensorCovector<Space, T>& seed)
	{
		return element_pullback(
			[&](Tape<T>&, auto x)
			{
				for (auto& component : x)
					component = f(component);
				return x;
			},
			point, seed);
	}
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	auto normalization_pullback(const Element<Space, T>& point, const linalg::Covector<Space, T>& seed)
		-> std::expected<linalg::Covector<Space, T>, Failure>
	{
		if (!linalg::try_normalize(point))
			return std::unexpected(Failure{DerivativeError::invalid_value, {}, "normalize"});
		T scale{};
		TensorCovector<Space, T> w;
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			scale = std::max(scale, std::abs(point[i]));
			w.coefficients[i] = seed[i];
		}
		auto result = element_pullback(
			[&](Tape<T>& tape, auto x)
			{
				auto sum = tape.constant(T{});
				for (auto& component : x)
				{
					component = component / scale;
					sum = sum + component * component;
				}
				auto length = sqrt(sum);
				for (auto& component : x)
					component = component / length;
				return x;
			},
			point, w);
		if (!result)
			return std::unexpected(result.error());
		return linalg::euclidean_covector(result->coefficients);
	}
	template <typename T>
	auto powi(Variable<T> x, int exponent)
	{
		return x.tape->apply(
			"powi",
			[exponent](auto a)
			{
				return numeric::powi(a, exponent);
			},
			x);
	}
} // namespace almond::math::calculus::reverse

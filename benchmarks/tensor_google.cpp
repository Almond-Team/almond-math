#include <array>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <span>

#include "almond/math/tensor/contraction.hpp"

namespace
{
	using namespace almond::math;
	using X = VectorSpace<2>;
	using Y = VectorSpace<3>;
	using Z = VectorSpace<4>;
	using Input = tensor::View<double, X, Y, Z>;
	using Weights = tensor::Value<double, dual_t<Y>>;
	using Output = tensor::Value<double, X, Z>;
	enum class Path
	{
		view,
		copy,
		loops
	};

	template <Path Mode>
	auto evaluate(Input input, const Weights& weights) -> Output
	{
		if constexpr (Mode == Path::view)
			return tensor::contract<tensor::Axes<1, 0>>(input, weights);
		else if constexpr (Mode == Path::copy)
		{
			tensor::Value<double, X, Y, Z> copy;
			for (std::size_t i = 0; i < 2; ++i)
				for (std::size_t j = 0; j < 3; ++j)
					for (std::size_t k = 0; k < 4; ++k)
						copy.at({i, j, k}) = input.at({i, j, k});
			benchmark::DoNotOptimize(copy);
			return tensor::contract<tensor::Axes<1, 0>>(copy, weights);
		}
		else
		{
			Output output;
			for (std::size_t i = 0; i < 2; ++i)
				for (std::size_t k = 0; k < 4; ++k)
				{
					auto sum = input.at({i, 0, k}) * weights[0];
					for (std::size_t j = 1; j < 3; ++j)
						sum += input.at({i, j, k}) * weights[j];
					output(i, k) = sum;
				}
			return output;
		}
	}

	template <Path Mode>
	void contraction(benchmark::State& state)
	{
		std::array<double, 36> data{};
		auto input = *Input::make(std::span{data}, {16, 5, 1});
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				for (std::size_t k = 0; k < 4; ++k)
					input.at({i, j, k}) = static_cast<double>(100 * i + 10 * j + k);
		Weights weights;
		weights[0] = 1;
		weights[1] = -2;
		weights[2] = 4;
		const auto sample = evaluate<Mode>(input, weights);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t k = 0; k < 4; ++k)
				if (sample(i, k) != static_cast<double>(300 * i + 60 + 3 * k))
				{
					state.SkipWithError("Wrong typed contraction");
					return;
				}
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(data);
			benchmark::DoNotOptimize(weights);
			auto result = evaluate<Mode>(input, weights);
			benchmark::DoNotOptimize(result);
		}
		state.counters["copy_bytes"] = Mode == Path::copy ? 192 : 0;
		state.counters["scalar_mul"] = 24;
		state.counters["scalar_add"] = 16;
	}
} // namespace
BENCHMARK_TEMPLATE(contraction, Path::view)->Name("algebra/contract/view");
BENCHMARK_TEMPLATE(contraction, Path::copy)->Name("algebra/contract/copy");
BENCHMARK_TEMPLATE(contraction, Path::loops)->Name("algebra/contract/loops");

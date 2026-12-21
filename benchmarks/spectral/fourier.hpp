#pragma once
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include "control.hpp"

namespace spectral_controls
{
	/// Independent control for one DFT bin of a shifted unit impulse.
	struct Fourier
	{
		using Value = std::complex<double>;
		using Table = std::pmr::vector<Value>;
		static constexpr std::size_t calls = 64;
		static constexpr std::size_t required_bytes = calls * sizeof(Value);
		static constexpr std::size_t model_flops = 4 * calls; // real input times complex phase and accumulation
		static auto prepare(std::pmr::memory_resource& resource) -> Table
		{
			Table phases(&resource);
			phases.reserve(calls);
			for (std::size_t i = 0; i < calls; ++i)
				phases.push_back(std::polar(1., -2. * std::numbers::pi * static_cast<double>(i) / calls));
			return phases;
		}
		static auto run(const Table& plan, cost::Counts* counter = nullptr) -> Value
		{
			Value bin{};
			for (std::size_t i = 0; i < calls; ++i)
			{
				bin += signal.at(i) * plan.at(i);
				if (counter)
					++counter->calls;
			}
			return bin;
		}
		static auto correct(Value bin) -> bool
		{
			return std::abs(bin - Value{0., -1.}) < 2e-13;
		}
		inline static std::array<double, calls> signal = []
		{
			std::array<double, calls> data{};
			data.at(calls / 4) = 1.;
			return data;
		}();
	};
} // namespace spectral_controls

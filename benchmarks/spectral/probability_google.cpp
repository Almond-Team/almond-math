#include <string>

#include "almond/math/batch/categorical.hpp"
#include "almond/math/linalg/dense_cholesky.hpp"
#include "almond/math/statistics/moments.hpp"
#include "google.hpp"

namespace spectral_controls
{
	namespace
	{
		using namespace almond::math;
		using Table = probability::CategoricalTable;
		using Word = sampling::Word;
		constexpr std::size_t samples = 4096;
		constexpr auto words = []
		{
			std::array<Word, samples> data{};
			for (Word i = 0; i < samples; ++i)
				data[i] = i << 20;
			return data;
		}();
		constexpr auto columns = []
		{
			std::array<Word, samples> data{};
			for (Word i = 0; i < samples; ++i)
				data[i] = i % 256;
			return data;
		}();

		template <bool alias, bool batch_api>
		struct Selection
		{
			static constexpr std::size_t calls = samples, required_bytes = 256 * sizeof(Table::Bin),
										 setup_allocations = 5;
			static constexpr std::size_t model_flops = 0; // Integer lookups only.
			static auto prepare(std::pmr::memory_resource& memory)
			{
				std::array<double, 256> weights{};
				for (std::size_t i = 0; i < 256; ++i)
					weights[i] = double((i % 2) * (i % 4));
				return Table::make({1, 1}, weights, memory).value();
			}
			static auto run(const Table& plan, cost::Counts* observer = nullptr)
			{
				std::array<Word, samples> output;
				if constexpr (batch_api)
				{
					const auto input = *StridedSpan<const Word>::make(std::span{words}, samples);
					const auto choices = *StridedSpan<const Word>::make(std::span{columns}, samples);
					auto result = *StridedSpan<Word>::make(std::span{output}, samples);
					if constexpr (alias)
						batch::categorical(plan, input, result, choices).value();
					else
						batch::categorical(plan, input, result).value();
				}
				else
					for (std::size_t i = 0; i < samples; ++i)
						output[i] = alias ? *plan.select_alias(columns[i], words[i]) : *plan.select_cdf(words[i]);
				if (observer)
					observer->calls += samples;
				return output;
			}
			static auto correct(const auto& output) -> bool
			{
				std::array<Word, 256> histogram{};
				for (auto i : output)
					++histogram.at(i);
				for (std::size_t i = 0; i < 256; ++i)
					if (histogram[i] != (i % 2) * (i % 4) * 16)
						return false;
				return true;
			}
		};
		// Isolate the smaller setup cost when no alias data or GPU transfer is needed.
		struct Prefix : Selection<false, false>
		{
			static constexpr std::size_t required_bytes = 256 * sizeof(double), setup_allocations = 1;
			static auto prepare(std::pmr::memory_resource& memory)
			{
				std::array<double, 256> weights{};
				for (std::size_t i = 0; i < 256; ++i)
					weights[i] = double((i % 2) * (i % 4));
				return probability::CategoricalCdf::make(weights, memory).value();
			}
			static auto run(const probability::CategoricalCdf& plan, cost::Counts* observer = nullptr)
			{
				std::array<Word, samples> output;
				for (std::size_t i = 0; i < samples; ++i)
					output[i] = static_cast<Word>(*plan.select(double(words[i]) * 0x1p-32));
				if (observer)
					observer->calls += samples;
				return output;
			}
		};
		struct Factor
		{
			static constexpr std::size_t calls = 16, required_bytes = 256 * sizeof(double),
										 model_flops = 2uz * 16 * 16 * 16;
			static auto prepare(std::pmr::memory_resource& memory)
			{
				std::array<double, 256> a{};
				for (std::size_t i = 0; i < 16; ++i)
					a[i * 16 + i] = 4;
				return linalg::DenseCholesky<double>::make(
						   *MatrixView<const double>::make(std::span{std::as_const(a)}, 16, 16, 16, 1), 0, memory)
				    .value();
			}
			static auto run(const linalg::DenseCholesky<double>& factor, cost::Counts* observer = nullptr)
			{
				std::array<double, 256> x{}, scratch;
				for (std::size_t i = 0; i < 16; ++i)
					x[i * 16 + i] = 1;
				const auto rhs = *MatrixView<const double>::make(std::span{std::as_const(x)}, 16, 16, 16, 1);
				const auto output = *MatrixView<double>::make(std::span{x}, 16, 16, 16, 1);
				factor.solve(rhs, output, scratch).value();
				if (observer)
					observer->calls += calls;
				return x;
			}
			static auto correct(const auto& x) -> bool
			{
				for (std::size_t i = 0; i < 256; ++i)
					if (x[i] != (i % 17 == 0 ? .25 : 0.))
						return false;
				return true;
			}
		};

		struct Merge
		{
			static constexpr std::size_t calls = 64, required_bytes = 0, setup_allocations = 0, model_flops = 63uz * 12;
			using Blocks = std::array<statistics::Moments<>, calls>;
			static auto prepare(std::pmr::memory_resource&)
			{
				Blocks blocks{};
				for (std::size_t i = 0; i < samples; ++i)
					blocks[i / 64].add(1e12 + double(i % 4 + 1)).value();
				return blocks;
			}
			static auto run(const Blocks& blocks, cost::Counts* observer = nullptr)
			{
				statistics::Moments<> combined;
				for (const auto& block : blocks)
					combined.merge(block).value();
				if (observer)
					observer->calls += calls;
				return combined;
			}
			static auto correct(const statistics::Moments<>& m) -> bool
			{
				return m.count() == samples && (*m.mean())[0] == 1e12 + 2.5 &&
				       std::abs(*m.variance(0, statistics::Normalization::population) - 1.25) < 1e-12;
			}
		};

		const auto registered =
			stages<Selection<false, false>>("laws/cdf/scalar") && stages<Selection<false, true>>("laws/cdf/batch") &&
			stages<Selection<true, false>>("laws/alias/scalar") && stages<Selection<true, true>>("laws/alias/batch") &&
			stages<Prefix>("laws/prefix") && stages<Factor>("laws/factor") && stages<Merge>("laws/merge");
	} // namespace
} // namespace spectral_controls

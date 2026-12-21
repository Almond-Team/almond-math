#include <benchmark/benchmark.h>
#include <numeric>
#include <string>
#include <vector>

#include "stream_lab.hpp"

namespace stream_lab
{
	namespace
	{
		enum class Path
		{
			reference,
			public_api,
			mask,
			compact,
			prepared
		};
		void measure(benchmark::State& state, Path path)
		{
			using almond::math::StridedSpan;
			const auto count = static_cast<std::size_t>(state.range(3));
			const auto stride = static_cast<std::size_t>(state.range(0));
			const auto fill = static_cast<std::size_t>(state.range(1));
			const auto passes = static_cast<unsigned>(state.range(2));
			std::vector<Word> ids(count * stride), flags(count * stride), dst(count * stride, ~0u), packed(count),
				output(count);
			std::vector<std::size_t> positions(count);
			for (std::size_t i = 0; i < count; ++i)
			{
				ids[i * stride] = static_cast<Word>(count - 1 - i) * 65537u;
				flags[i * stride] = static_cast<Word>(i % 4 < fill);
			}
			const auto in = *StridedSpan<const Word>::make(std::span<const Word>{ids}, count, stride);
			const auto mask = *StridedSpan<const Word>::make(std::span<const Word>{flags}, count, stride);
			const auto out = *StridedSpan<Word>::make(std::span{dst}, count, stride);
			const auto pack = [&](bool compact)
			{
				std::size_t n = 0;
				for (std::size_t i = 0; i < count; ++i)
					if (!compact || mask[i])
					{
						positions[n] = i;
						packed[n++] = in[i];
					}
				return n;
			};
			const auto active = pack(true);
			for (Word lane = 0; lane < 4; ++lane)
			{
				const PhiloxChannel check{{~0u, 42}, ~0u, ~0u - lane, 77};
				dense(check, packed.data(), output.data(), active);
				for (std::size_t j = 0; j < active; ++j)
					if (output[j] != check(in[positions[j]]))
					{
						state.SkipWithError("invalid active ID or lane");
						return;
					}
			}
			const auto run = [&]()
			{
				auto n = active;
				if (path == Path::mask || path == Path::compact)
					n = pack(path == Path::compact);
				for (unsigned pass = 0; pass < passes; ++pass)
				{
					const PhiloxChannel stream{{123456789, 4}, pass, pass % 4, 0};
					if (path == Path::reference)
						scalar(stream, ids.data(), flags.data(), dst.data(), count, stride);
					else if (path == Path::public_api)
					{
						if (!almond::math::batch::philox_words(stream, in, out, mask))
							return false;
					}
					else
					{
						dense(stream, packed.data(), output.data(), n);
						if (path != Path::prepared)
							for (std::size_t j = 0; j < n; ++j)
								if (path != Path::mask || mask[j])
									out[positions[j]] = output[j];
					}
					benchmark::ClobberMemory();
				}
				return true;
			};
			bool verified = run();
			const PhiloxChannel last{{123456789, 4}, passes - 1, (passes - 1) % 4, 0};
			for (std::size_t i = 0; i < count && verified; ++i)
				verified = path == Path::prepared ? i >= active || output[i] == last(in[positions[i]]) :
				                                    out[i] == (mask[i] ? last(in[i]) : ~0u);
			if (!verified)
			{
				state.SkipWithError("Philox ID or mask mismatch");
				return;
			}
			for (auto _ : state)
				benchmark::DoNotOptimize(run());
			state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(active * passes));
			state.counters["active"] = static_cast<double>(active);
			state.counters["passes"] = passes;
		}
		auto register_streams() -> bool
		{
			for (const auto& [name, path] : {std::pair{"scalar", Path::reference},
			                                 {"public", Path::public_api},
			                                 {"mask", Path::mask},
			                                 {"compact", Path::compact},
			                                 {"prepared", Path::prepared}})
			{
				auto* item = benchmark::RegisterBenchmark((std::string{"streams/"} + name).c_str(), measure, path);
				for (auto n : {1, 7, 31, 32, 33, 63, 64, 65, 257, 65536})
					for (auto fill : {1, 4})
						for (auto stride : {1, 3})
							for (auto reuse : {1, 2, 4, 8})
								if ((n == 257 || n == 65536) || (stride == 1 && reuse == 1))
									item->Args({stride, fill, reuse, n});
				item->UseRealTime();
			}
			return true;
		}
		const bool registered = register_streams();
	} // namespace
} // namespace stream_lab

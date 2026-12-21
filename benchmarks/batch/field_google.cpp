#include <benchmark/benchmark.h>

#include "almond/math/batch/psh.hpp"
#include "almond/math/gp/regression.hpp"
#include "almond/math/markov/transition.hpp"
#include "almond/math/spectral/sh/filter.hpp"
#include "almond/math/wavelet/plan.hpp"
#include "field_kernels.hpp"

namespace field_lab
{
	namespace
	{
		using namespace almond::math;
		enum class Path
		{
			scalar,
			api,
			cpp,
			packed
		};
		void measure(benchmark::State& state, Operation op, Path path)
		{
			const auto n = std::size_t(state.range(0)), stride = std::size_t(state.range(1)),
					   reuse = std::size_t(state.range(2));
			const auto width = op == Operation::psh ? 56uz : op == Operation::markov ? 2uz : 16uz;
			const auto outputs = op == Operation::markov || op == Operation::mean ? 1uz : width;
			gp::Vector aos(width * n * stride), x(width * n), y(outputs * n), dst(outputs * n * stride), reference(y),
				gain(width);
			for (std::size_t j = 0; j < n; ++j)
				for (std::size_t k = 0; k < width; ++k)
				{
					auto value = double((j * 661 + 37 * k + 103) % 997) / 997;
					aos[(j * width + k) * stride] = (op == Operation::markov && k == 0) ? double(j % 2) : value;
				}
			auto pack = [&]
			{
				for (std::size_t j = 0; j < n; ++j)
					for (std::size_t k = 0; k < width; ++k)
						x[k * n + j] = aos[(j * width + k) * stride];
			};
			auto unpack = [&]
			{
				for (std::size_t j = 0; j < n; ++j)
					for (std::size_t k = 0; k < outputs; ++k)
						dst[(j * outputs + k) * stride] = y[k * n + j];
			};
			pack();
			psh::Zonal<3> kernel;
			kernel.add(.37, .5, {1, .8, {.7, 0}}).value();
			std::array<double, 4> bands{};
			if (op == Operation::sh || op == Operation::psh)
			{
				for (std::size_t l = 0; l <= 3; ++l)
				{
					auto v = kernel.bands()[l];
					bands[l] = v.intensity;
					for (std::size_t k = l * l; k < (l + 1) * (l + 1); ++k)
					{
						gain[k] = v.intensity;
						if (op == Operation::psh)
						{
							gain[k + 16] = v.circular;
							if (l >= 2)
								gain[k + 28] = gain[k + 40] = v.linear.real;
						}
					}
				}
			}
			const auto chain = markov::Transition::make(2, std::array{.9, .1, .2, .8}).value();
			const auto lifting =
				wavelet::Plan::make({16, n, 1}, 1, wavelet::Filter::cdf53, wavelet::Boundary::periodic).value();
			gp::Vector scratch(lifting.scratch()), zero(n);
			gp::Model model;
			const gp::Revision rev{1, 1, 1};
			if (op == Operation::mean)
			{
				gp::Vector gram(256), obs(16);
				for (unsigned k = 0; k < 16; ++k)
				{
					gram[k * 17uz] = 1;
					obs[k] = double(k + 1) / 16;
				}
				model.prepare(gram, gp::Vector(16, .05), 0, rev).value();
				model.update(obs, gp::Vector(16), rev).value();
				std::ranges::copy(model.alpha(), gain.begin());
			}
			auto api = [&]
			{
				if (op == Operation::markov)
				{
					for (std::size_t j = 0; j < n; ++j)
						y[j] = double(chain.step(std::size_t(x[j]), x[n + j]).value());
				}
				else if (op == Operation::mean)
					model.predict_mean_into(x, zero, rev, y).value();
				else if (op == Operation::lifting)
				{
					for (std::size_t k = 0; k < 16; ++k)
						for (std::size_t j = 0; j < n; ++j)
							y[j * 16 + k] = x[k * n + j];
					lifting.transform<double>(y, scratch).value();
				}
				else
				{
					auto out = MatrixView<double>::make(std::span(y), width, n, n, 1).value();
					if (op == Operation::sh)
					{
						std::ranges::copy(x, y.begin());
						sh::filter(out, bands).value();
					}
					else
						batch::filter_psh<3>(
							kernel, MatrixView<const double>::make(std::span<const double>(x), width, n, n, 1).value(),
							out)
							.value();
				}
			};
			scalar(op, x.data(), reference.data(), gain.data(), n);
			auto run = [&]
			{
				if (path == Path::packed)
					pack();
				for (std::size_t i = 0; i < reuse; ++i)
				{
					if (path == Path::api)
						api();
					else
						(path == Path::scalar ? scalar : planes)(op, x.data(), y.data(), gain.data(), n);
					benchmark::ClobberMemory();
				}
				if (path == Path::packed)
					unpack();
				benchmark::ClobberMemory();
			};
			run();
			for (std::size_t j = 0; j < n; ++j)
				for (std::size_t k = 0; k < outputs; ++k)
				{
					auto actual = path == Path::packed ?
					                  dst[(j * outputs + k) * stride] :
					                  y[op == Operation::lifting && path == Path::api ? j * 16 + k : k * n + j];
					if (!(std::abs(reference[k * n + j] - actual) <= 1e-13))
					{
						state.SkipWithError("invalid result");
						return;
					}
				}
			for (auto _ : state)
				run();
			state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n * reuse));
		}
		const auto registration = []
		{
			unsigned op = 0;
			for (auto name : {"sh", "psh", "lifting", "markov", "mean"})
			{
				unsigned path = 0;
				for (auto kind : {"scalar", "public", "cpp", "packed"})
				{
					auto b = benchmark::RegisterBenchmark(("field/" + std::string(name) + "/" + kind).c_str(), measure,
					                                      Operation(op), Path(path++))
					             ->UseRealTime();
					for (int n : {1, 7, 8, 9, 65, 257, 4096})
						for (int stride : {1, 3})
							for (int reuse : {1, 4})
								if ((n == 65 || n == 4096) || (stride == 1 && reuse == 1))
									b->Args({n, stride, reuse});
				}
				++op;
			}
			return true;
		}();
	} // namespace
} // namespace field_lab

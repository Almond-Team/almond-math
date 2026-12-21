#include <benchmark/benchmark.h>
#include <numbers>

#include "almond/math/spectral/fft/plan.hpp"
#include "fft_lab.hpp"
namespace fft_lab
{
	namespace
	{
		using namespace almond::math;
		using Pair = numbers::Complex<float>;
		enum class Path
		{
			scalar,
			sse2,
			avx2,
			api,
			adjacent,
			independent,
			direct,
			tiled,
			packed
		};
		template <Path path>
		void measure(benchmark::State& state)
		{
			const auto n = std::size_t(state.range(0)), batch = std::size_t(state.range(1)),
					   stride = std::size_t(state.range(2)), reuse = std::size_t(state.range(3));
			const auto total = n * batch;
			constexpr bool explicit_simd = path == Path::sse2 || path == Path::avx2;
			constexpr bool vertical = explicit_simd || path == Path::independent || path == Path::packed;
			constexpr bool prepared =
				explicit_simd || path == Path::independent || path == Path::adjacent || path == Path::scalar;
			constexpr bool transpose = path == Path::direct || path == Path::tiled;
			std::vector<Pair> src(total * stride), dst(src.size()), control(total);
			std::vector<float> re(total), im(total), r(total), i(total), c(n), s(n);
			std::vector<std::size_t> rev(n);
			for (std::size_t j = 1; j < n; j++)
				rev[j] = rev[j / 2] / 2 + (j % 2) * (n / 2);
			for (std::size_t h = 1; h < n; h *= 2)
				for (std::size_t j = 0; j < h; j++)
				{
					auto t = -std::numbers::pi * double(j) / double(h);
					c[h + j] = float(std::cos(t));
					s[h + j] = float(std::sin(t));
				}
			for (std::size_t j = 0; j < total; j++)
				src[j * stride] = Pair{float(std::sin(double(j) * .341)), float(std::cos(double(j) * .712))};
			constexpr Index<1> axes{0};
			const Index<2> shape{n, batch}, steps{batch * stride, stride};
			const auto key = spectral::Layout<float, 2>::make(shape, axes).value();
			auto plan = spectral::Plan<float, 2>::make(key).value();
			std::vector<Pair> work(plan.scratch_size());
			auto x = TensorView<const Pair, 2>::make(std::span<const Pair>{src}, shape, steps).value();
			auto y = TensorView<Pair, 2>::make(std::span{dst}, shape, steps).value();
			auto ref = TensorView<Pair, 2>::make(std::span{control}, shape, {batch, 1}).value();
			plan.execute(x, ref, work).value();
			auto visit = [&](auto fn)
			{
				const auto tile = path == Path::tiled ? 16uz : std::max(n, batch);
				for (std::size_t a = 0; a < batch; a += tile)
					for (std::size_t b = 0; b < n; b += tile)
						for (std::size_t j = a; j < std::min(a + tile, batch); j++)
							for (std::size_t k = b; k < std::min(b + tile, n); k++)
								fn((k * batch + j) * stride, vertical ? k * batch + j : j * n + k);
			};
			auto pack = [&]
			{
				if constexpr (vertical)
				{
					for (std::size_t j = 0; j < total; j++)
					{
						re[j] = src[j * stride].real;
						im[j] = src[j * stride].imaginary;
					}
				}
				else
					visit(
						[&](auto in, auto out)
						{
							re[out] = src[in].real;
							im[out] = src[in].imaginary;
						});
			};
			auto unpack = [&]
			{
				if constexpr (vertical)
				{
					for (std::size_t j = 0; j < total; j++)
						dst[j * stride] = {r[j], i[j]};
				}
				else
					visit(
						[&](auto out, auto in)
						{
							dst[out] = {r[in], i[in]};
						});
			};
			pack();
			auto run = [&]
			{
				if constexpr (!prepared && path != Path::api)
					pack();
				for (std::size_t rep = 0; rep < reuse; rep++)
				{
					if constexpr (path == Path::api)
					{
						plan.execute(x, y, work).value();
					}
					else
					{
						if constexpr (vertical)
						{
							for (std::size_t k = 0; k < n; k++)
							{
								std::copy_n(re.data() + rev[k] * batch, batch, r.data() + k * batch);
								std::copy_n(im.data() + rev[k] * batch, batch, i.data() + k * batch);
							}
							constexpr auto kernel = path == Path::sse2 ? &independent_sse2 :
							                        path == Path::avx2 ? &independent_avx2 :
							                                             &independent;
							kernel(r.data(), i.data(), c.data(), s.data(), n, batch);
						}
						else
						{
							for (std::size_t j = 0; j < total; j += n)
								for (std::size_t k = 0; k < n; k++)
								{
									r[j + k] = re[j + rev[k]];
									i[j + k] = im[j + rev[k]];
								}
							auto apply = path == Path::scalar ? &scalar : &adjacent;
							apply(r.data(), i.data(), c.data(), s.data(), n, batch);
						}
					}
					benchmark::ClobberMemory();
				}
				if constexpr (transpose || path == Path::packed)
					unpack();
			};
			run();
			if constexpr (prepared)
				unpack();
			for (std::size_t j = 0; j < total; j++)
			{
				const auto delta = control[j] - dst[j * stride];
				if (!(std::hypot(delta.real, delta.imaginary) <=
				      .0001f + .00002f * std::hypot(control[j].real, control[j].imaginary)))
				{
					state.SkipWithError("FFT mismatch");
					return;
				}
			}
			for (auto _ : state)
				run();
			state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(total * reuse));
		}
		template <Path path>
		auto add(const char* name)
		{
			auto b = benchmark::RegisterBenchmark(name, measure<path>)->UseRealTime();
			for (int batch : {1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 255, 256, 257})
				for (int stride : {1, 3})
					for (int repeat : {1, 2, 4, 8})
						if ((batch == 33 || batch == 256) || (stride == 1 && repeat == 1))
							b->Args({64, batch, stride, repeat});
			for (int stride : {1, 3})
				b->Args({1024, 65, stride, 1});
			return true;
		}
		const auto registered =
#ifdef ALMOND_FFT_X86_LAB
			add<Path::sse2>("fft/sse2") && add<Path::avx2>("fft/avx2") &&
#endif
			add<Path::api>("fft/public") && add<Path::scalar>("fft/scalar") &&
			add<Path::independent>("fft/independent") && add<Path::adjacent>("fft/adjacent") &&
			add<Path::direct>("fft/direct") && add<Path::tiled>("fft/tiled") && add<Path::packed>("fft/packed");
	} // namespace
} // namespace fft_lab

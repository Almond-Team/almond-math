#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>

#include "almond/math/batch.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		namespace am = almond::math;
		namespace g = am::geometry;
		using Channels = std::array<std::vector<float>, 3>;
		using Clock = std::chrono::steady_clock;
		constexpr double tolerance = 2e-5;
		constexpr unsigned warmup = 2, samples = 9;
		constexpr float rows[3][4] = {
			{0.75f, -0.125f, 0.0625f, 1.25f}, {0.25f, 0.625f, -0.125f, -0.5f}, {-0.125f, 0.0625f, 0.75f, 0.375f}};

		template <class T>
		auto view(Channels& a)
		{
			using S = am::StridedSpan<T>;
			auto axis = [&](auto& v)
			{
				return *S::make(std::span<T>{v}, v.size());
			};
			return *g::PointSetView<T>::from_soa({axis(a[0]), axis(a[1]), axis(a[2])});
		}

		struct Data
		{
			unsigned n;
			Channels src;
			g::Affine<float> map;
			explicit Data(unsigned count) : n(count)
			{
				for (auto& c : src)
					c.resize(n);
				for (unsigned i = 0; i < n; ++i)
				{
					src[0][i] = static_cast<float>(i % 53) * 0.13f - 3;
					src[1][i] = static_cast<float>((7 * i + 3) % 67) * 0.11f - 2;
					src[2][i] = static_cast<float>((5 * i + 9) % 73) * 0.17f - 7;
				}
				for (unsigned i = 0; i < 3; ++i)
					for (unsigned j = 0; j < 3; ++j)
						map.linear(i, j) = rows[i][j];
				map.translation = g::Displacement<float>{am::linalg::make_vec(rows[0][3], rows[1][3], rows[2][3])};
			}
			void pack(Words& words) const
			{
				for (unsigned r = 0; r < 3; ++r)
				{
					for (unsigned i = 0; i < n; ++i)
						words[r * n + i] = std::bit_cast<unsigned>(src[r][i]);
					for (unsigned c = 0; c < 4; ++c)
						words[3 * n + 4 * r + c] = std::bit_cast<unsigned>(rows[r][c]);
				}
			}
			auto reference(unsigned passes) const
			{
				std::vector<double> expected(3uz * n);
				for (unsigned i = 0; i < n; ++i)
				{
					std::array<double, 3> point{src[0][i], src[1][i], src[2][i]};
					for (unsigned pass = 0; pass < passes; ++pass)
					{
						const auto input = point;
						for (unsigned r = 0; r < 3; ++r)
						{
							double sum = map.translation.coordinates()[r];
							for (unsigned c = 0; c < 3; ++c)
								sum += map.linear(r, c) * input[c];
							point[r] = sum;
						}
					}
					for (unsigned r = 0; r < 3; ++r)
						expected[r * n + i] = point[r];
				}
				return expected;
			}
			void validate(std::string_view path, const std::vector<double>& expected, auto get) const
			{
				for (unsigned r = 0; r < 3; ++r)
					for (unsigned i = 0; i < n; ++i)
					{
						const auto e = expected[r * n + i];
						const double v = get(r, i);
						if (!std::isfinite(v) || !std::isfinite(e) || std::abs(v - e) > tolerance * (1 + std::abs(e)))
							throw std::runtime_error(
								std::format("{} point {} component {} input ({},{},{}) expected {} actual {}", path, i,
								            "XYZ"[r], src[0][i], src[1][i], src[2][i], e, v));
					}
			}
			void check(const Words& out, const std::vector<double>& expected) const
			{
				require(out.size() == expected.size(), "wrong XYZ word count");
				validate("gpu", expected,
				         [&](unsigned r, unsigned i)
				         {
							 return std::bit_cast<float>(out[r * n + i]);
						 });
			}
			double cpu(unsigned passes, const std::vector<double>& expected)
			{
				std::array<Channels, 2> buffers;
				for (auto& buffer : buffers)
					for (auto& channel : buffer)
						channel.resize(n);
				const auto initial = view<const float>(src);
				const std::array inputs{view<const float>(buffers[0]), view<const float>(buffers[1])};
				const std::array outputs{view<float>(buffers[0]), view<float>(buffers[1])};
				std::vector<double> times;
				for (unsigned k = 0; k < warmup + samples; ++k)
				{
					const auto start = Clock::now();
					for (unsigned j = 0; j < passes; ++j)
					{
						const auto& input = j ? inputs[(j - 1) % 2] : initial;
						if (!am::batch::transform_points(map, input, outputs[j % 2]))
							throw std::runtime_error("CPU rejected XYZ");
					}
					const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
					if (k >= warmup)
						times.push_back(elapsed);
					validate("cpu", expected,
					         [&](unsigned r, unsigned i)
					         {
								 return buffers[(passes - 1) % 2][r][i];
							 });
				}
				std::ranges::sort(times);
				return times[samples / 2];
			}
		};

		void measure(Suite& suite, const Pipeline& pipeline, Data& data, unsigned passes)
		{
			const auto reference = data.reference(passes);
			const auto cpu = data.cpu(passes, reference);
			std::vector<Times> measured;
			suite.host.xyz(pipeline, data.n,
			               {passes, warmup + samples,
			                [&](Words& words)
			                {
								data.pack(words);
							},
			                [&](const Words& out, const Times& t)
			                {
								data.check(out, reference);
								measured.push_back(t);
							}});
			require(measured.size() == warmup + samples, "incomplete XYZ samples");
			auto median = [&](auto fn)
			{
				std::vector<double> values;
				for (unsigned i = warmup; i < measured.size(); ++i)
					values.push_back(fn(measured[i]));
				std::ranges::sort(values);
				return values[samples / 2];
			};
			auto row = [&](std::string_view mode, double total)
			{
				std::cout << "xyz\t" << mode << '\t' << data.n << '\t' << passes << '\t' << cpu << '\t'
				          << measured.front().setup << '\t' << total << '\t';
				if (measured.front().gpu)
					std::cout << median(
						[](const Times& t)
						{
							return t.gpu.value();
						});
				else
					std::cout << "unavailable";
				std::cout << "\tno-separate-copy\tprecise-column/ir/measure_xyz.spv\tpass\n";
			};
			row(passes == 1 ? "prepared" : "resident", median(
														   [](const Times& t)
														   {
															   return t.submit + t.wait;
														   }));
			row("exchange", median(
								[](const Times& t)
								{
									return t.exchange;
								}));
		}
	} // namespace
	void xyz_comparison_cases()
	{
		Data data(65);
		const auto expected = data.reference(1);
		Words good;
		for (auto e : expected)
			good.push_back(std::bit_cast<unsigned>(static_cast<float>(e)));
		data.check(good, expected);
		auto reject = [&](const Words& bad)
		{
			try
			{
				data.check(bad, expected);
			}
			catch (const std::runtime_error&)
			{
				return;
			}
			throw std::runtime_error("XYZ mismatch missed");
		};
		for (auto index : {data.n, 2 * data.n, 3 * data.n - 1})
		{
			auto changed = good;
			changed[index] = std::bit_cast<unsigned>(std::numeric_limits<float>::quiet_NaN());
			reject(changed);
		}
		auto wrong = good;
		std::swap(wrong[data.n], wrong[2uz * data.n]);
		reject(wrong);
		wrong.pop_back();
		reject(wrong);
		std::swap(data.map.linear(1, 2), data.map.linear(2, 1));
		const auto swapped = data.reference(1);
		wrong.clear();
		for (auto e : swapped)
			wrong.push_back(std::bit_cast<unsigned>(static_cast<float>(e)));
		reject(wrong);
	}
	void measure_xyz(Suite& suite)
	{
		const Pipeline pipeline{suite.root / "precise-column/ir/measure_xyz.spv"};
		Data empty(0);
		empty.cpu(1, {});
		suite.host.xyz(pipeline, 0, {1, 1, {}, {}});
		for (auto count : {1u, 63u, 64u, 65u, 257u, 1024u, 65536u})
		{
			Data data(count);
			for (auto passes : {1u, 2u, 3u, 8u})
				measure(suite, pipeline, data, passes);
		}
	}
} // namespace gpu_tests

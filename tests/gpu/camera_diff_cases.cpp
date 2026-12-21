#include <array>
#include <bit>
#include <cmath>
#include <limits>

#include "camera_full_cases.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	namespace
	{
		constexpr unsigned input_words = 20, output_words = 44, full_count = 137;
		using Sample = std::array<float, input_words>;
		struct Reference
		{
			std::array<double, output_words> values{};
		};
		auto sample(unsigned i) -> Sample
		{
			unsigned flags = i < 128 ? i : 9;
			float z = (flags & 1) ? 4.f : -4.f;
			Sample a{static_cast<float>(flags),
			         2,
			         -1,
			         z,
			         2,
			         4,
			         1,
			         2,
			         1,
			         (flags & 64) ? -.5f : 0.f,
			         1,
			         10,
			         24,
			         4,
			         1,
			         16,
			         0,
			         0,
			         0,
			         4};
			switch (i)
			{
				case 129:
					a[6] = 1.2f;
					a[7] = 2.625f;
					a[1] = -0.31f;
					break;
				case 130:
					a[3] = 0;
					break;
				case 131:
					a[8] = std::numeric_limits<float>::infinity();
					break;
				case 132:
					a[19] = 0;
					break;
				case 133:
					a[3] = -4;
					break;
				case 134:
					a[1] = 0.0000001f;
					a[2] = -0.0000001f;
					break;
				case 135:
					a[14] = a[15] = 0;
					a[17] = 1;
					a[8] = a[10] = 0;
					break;
				case 136:
					a[8] = a[1];
					a[9] = a[2];
					a[10] = a[3];
					break;
				default:
					break;
			}
			return a;
		}
		auto reference(const Sample& packed) -> Reference
		{
			// Promote exactly the values loaded by the kernel, including rounded off-axis centers.
			std::array<double, input_words> a{};
			std::ranges::copy(packed, a.begin());
			auto flags = static_cast<unsigned>(a[0]);
			bool ortho = (flags & 32) != 0;
			double sign = (flags & 1) ? 1. : -1., sy = (flags & 8) ? -1. : 1.;
			double w = ortho ? 1. : sign * a[3];
			Reference expected;
			auto& r = expected.values;
			if (w == 0 || a[19] == 0)
			{
				r[0] = r[1] = w == 0 ? 9 : 2;
				return expected;
			}
			double depth = ortho ? (sign * a[3] - 3) / 3 : 2 - 6 / w;
			r[42] = (flags & 4) ? 1 - depth : depth;
			double half = (flags & 16) && !ortho ? 0.5 : 0.;
			double fx = a[4], fy = sy * a[5];
			r[2] = r[43] = 10 + half + (ortho ? 2 : a[6]) + fx * a[1] / w;
			r[3] = 20 + half + a[7] + fy * a[2] / w;
			if (!std::isfinite(a[8]))
			{
				r[1] = 1;
				return expected;
			}
			const double slope = ortho ? 0 : sign / w, alpha = slope * a[10];
			r[4] = fx / w;
			r[7] = fy / w;
			r[8] = -slope * fx * a[1] / w;
			r[9] = -slope * fy * a[2] / w;
			r[10] = a[1] / w;
			r[13] = sy * a[2] / w;
			r[14] = 1;
			r[17] = 1;
			for (unsigned j = 0; j < 7; ++j)
			{
				auto b = 4 + 2 * j;
				r[20 + j] = 2 * r[b] - r[b + 1];
				if (j < 3)
				{
					r[18] += r[b] * a[8 + j];
					r[19] += r[b + 1] * a[8 + j];
					r[27] += r[20 + j] * a[8 + j];
				}
			}
			double dx = r[2] - a[11], dy = r[3] - a[12];
			r[28] = -2 * alpha * r[18];
			r[29] = -2 * alpha * r[19];
			for (unsigned j = 0; j < 3; ++j)
			{
				double x = r[4 + 2 * j], y = r[5 + 2 * j];
				double bx = -alpha * x - (j == 2 ? slope * r[18] : 0);
				double by = -alpha * y - (j == 2 ? slope * r[19] : 0);
				r[30 + j] = x * r[18] + y * r[19] + bx * dx + by * dy;
				double s = a[13 + j], d = a[16 + j];
				r[33] += x * x * s;
				r[34] += x * y * s;
				r[35] += y * y * s;
				r[36] += 2 * x * bx * s + x * x * d;
				r[37] += (x * by + y * bx) * s + x * y * d;
				r[38] += 2 * y * by * s + y * y * d;
			}
			r[39] = (dx * dx + dy * dy) / 2;
			r[40] = 2 * a[1] * a[8];
			r[41] = 2 * r[18] - r[19];
			return expected;
		}
		auto mode(unsigned j) -> const char*
		{
			if (j < 2)
				return "status";
			if (j < 4)
				return "xy";
			if (j < 10)
				return "Jp";
			if (j < 18)
				return "Jk";
			if (j < 20)
				return "JVP";
			if (j < 27)
				return "VJP";
			if (j == 27 || j == 41)
				return "pair";
			if (j < 30)
				return "D2";
			if (j < 33)
				return "Hv";
			if (j < 36)
				return "C";
			if (j < 39)
				return "dC";
			if (j == 39)
				return "loss";
			if (j == 40)
				return "square";
			return "screen";
		}
		void exercise(Suite& suite, const std::string& path, unsigned count)
		{
			Words input;
			std::vector<Reference> refs;
			for (unsigned i = 0; i < count; ++i)
			{
				auto data = sample(count == 1 ? 128 : i);
				input.push_back(static_cast<unsigned>(data[0]));
				for (unsigned j = 1; j < input_words; ++j)
					input.push_back(std::bit_cast<unsigned>(data[j]));
				refs.push_back(reference(data));
			}
			auto visit = [&](auto emit)
			{
				for (unsigned i = 0; i < count; ++i)
				{
					const auto& r = refs[i].values;
					for (unsigned j = 0; j < output_words; ++j)
					{
						if (j >= 2 && (r[0] != 0 || (r[1] != 0 && j < 42)))
							continue;
						emit(i, j, r[j]);
					}
				}
			};
			auto key = [&](unsigned i, unsigned j)
			{
				std::cout << path << '\t' << count << '\t' << i << '\t' << mode(j) << '\t' << j << '\t';
			};
			visit(
				[&](unsigned i, unsigned j, double value)
				{
					std::cout << "diff-expected\t";
					key(i, j);
					std::cout << value << '\n';
				});
			auto output = suite.run({suite.root / path}, input, static_cast<std::size_t>(output_words) * count, count);
			visit(
				[&](unsigned i, unsigned j, double)
				{
					auto bits = output.at(output_words * i + j);
					double actual = j < 2 ? static_cast<double>(bits) : static_cast<double>(std::bit_cast<float>(bits));
					std::cout << "diff-result\t";
					key(i, j);
					std::cout << actual << '\n';
				});
		}
	} // namespace
	void measure_covariance(Suite& suite)
	{
		covariance::measure(suite);
	}
	void camera_diff_cases(Suite& suite)
	{
		for (auto kind : {"source", "ir"})
			for (auto n : {0u, 1u, 22u})
				covariance::exercise(suite, kind, n);
		for (auto kind : {"source", "ir"})
			for (auto n : {0u, 1u, full_count})
				exercise(suite, std::string{"precise-column/"} + kind + "/camera_diff.spv", n);
	}
} // namespace gpu_tests

#pragma once
#include <array>
#include <bit>
#include <cmath>
#include <limits>

#include "almond/math/gpu/covariance.hpp"
#include "suite.hpp"

namespace gpu_tests::covariance
{
	using Layout = almond::math::gpu::CovarianceLayout;
	static_assert(Layout{}.compatible() && !Layout{2}.compatible() && !Layout{1, 32, 12}.compatible() &&
	              !Layout{1, 24, 16}.compatible());
	static_assert(Layout::spatial[1] == "xy" && Layout::spatial[2] == "xz" && Layout::pixel[2] == "yy");
	using Input = std::array<double, 21>;
	using Output = std::array<double, 16>;
	using Delta = std::array<double, 9>;
	using Pixel = std::array<double, 3>;
	inline auto fixture(unsigned i) -> Input
	{
		Input a{2, -1, 4, 4, .5, -.25, 2, .75, 3, .25, -.5, 1, 1, 2, -1, 3, -2, .25, 2, -1, .5};
		if (i == 0)
		{
			a = {2, -1, 4, 1, 1, 0, 1, 0, 0};
			a[13] = a[19] = 1;
		}
		if (i == 1)
		{
			a[4] = a[5] = a[7] = 0;
		}
		if (i == 2)
		{
			for (unsigned j = 3; j < 9; ++j)
				a[j] = 0;
		}
		if (i == 3)
		{
			for (unsigned j = 9; j < 18; ++j)
				a[j] = j < 12 ? a[j - 9] : 0;
		}
		if (i == 4)
		{
			a[0] = -1.75;
			a[1] = .125;
			a[2] = 3.5;
		}
		if (i >= 6 && i <= 14)
		{
			for (unsigned j = 9; j < 18; ++j)
				a[j] = j == i + 3 ? 1 : 0;
		}
		if (i == 15)
		{
			a[3] = 1;
			a[4] = 2;
			a[5] = -3;
			a[6] = 4;
			a[7] = -6;
			a[8] = 9;
		}
		if (i == 16)
			a[2] = 0;
		if (i == 17)
			a[0] = std::numeric_limits<double>::quiet_NaN();
		if (i == 18)
			a[5] = std::numeric_limits<double>::infinity();
		if (i == 19)
			a[12] = std::numeric_limits<double>::quiet_NaN();
		if (i == 20)
			a[3] = -1;
		if (i == 21)
		{
			a[3] = a[6] = a[8] = 1;
			a[4] = a[5] = a[7] = -.75;
		} // All 2x2 minors positive.
		return a;
	}
	inline auto evaluate(const Input& a, const Delta& d = {}) -> std::pair<Pixel, Pixel>
	{
		const auto z = a[2];
		std::array<double, 6> j{2 / z, 0, -2 * a[0] / (z * z), 0, -4 / z, 4 * a[1] / (z * z)};
		std::array<double, 6> b{};
		for (unsigned k = 0; k < 6; ++k)
			b[k] = -d[2] * j[k] / z;
		b[2] -= (j[0] * d[0] + j[2] * d[2]) / z;
		b[5] -= (j[4] * d[1] + j[5] * d[2]) / z;
		constexpr std::array<unsigned, 9> matrix{3, 4, 5, 4, 6, 7, 5, 7, 8};
		Pixel c{}, dc{};
		for (unsigned k = 0; k < 3; ++k)
			for (unsigned r = 0; r < 3; ++r)
				for (unsigned s = 0; s < 3; ++s)
				{
					auto u = (k == 2 ? 3u : 0u) + r, v = (k ? 3u : 0u) + s, h = matrix[3 * r + s];
					c[k] += j[u] * a[h] * j[v];
					dc[k] += (b[u] * j[v] + j[u] * b[v]) * a[h] + j[u] * j[v] * d[h];
				}
		return {c, dc};
	}
	inline auto reference(const Input& a, unsigned i) -> Output
	{
		if (i >= 16)
			return {i == 16 ? 9. : i < 20 ? 1. : 2.};
		Output out{};
		Delta d{};
		std::copy_n(a.begin() + 9, 9, d.begin());
		auto [c, dc] = evaluate(a, d);
		std::copy(c.begin(), c.end(), out.begin() + 1);
		std::copy(dc.begin(), dc.end(), out.begin() + 4);
		double pair = 0;
		for (unsigned j = 0; j < 9; ++j)
		{
			Delta e{};
			e[j] = 1;
			auto derivative = evaluate(a, e).second;
			for (unsigned k = 0; k < 3; ++k)
				out[7 + j] += derivative[k] * a[18 + k];
			pair += out[7 + j] * d[j];
		}
		for (unsigned k = 0; k < 3; ++k)
		{
			pair -= a[18 + k] * dc[k];
			if (i == 3)
				require(dc[k] == -2 * c[k], "radial direction");
		}
		require(std::abs(pair) < 1e-12, "packed adjoint");
		if (i == 0)
		{
			require(c == Pixel{.25, -.5, 1} && dc == Pixel{0, -.5, 0}, "rank one");
			constexpr std::array<double, 6> adj{0, -.5, -.125, 0, .25, .0625};
			require(std::equal(adj.begin(), adj.end(), out.begin() + 10), "correlation adjoint");
		}
		if (i >= 4 && i < 15)
		{
			auto l = a, r = a;
			constexpr double h = 1. / 65536;
			for (unsigned j = 0; j < 9; ++j)
			{
				l[j] -= d[j] * h;
				r[j] += d[j] * h;
			}
			auto minus = evaluate(l).first, plus = evaluate(r).first;
			for (unsigned k = 0; k < 3; ++k)
				require(std::abs((plus[k] - minus[k]) / (2 * h) - dc[k]) < 1e-8, "interior SPD difference");
		}
		return out;
	}
	inline void exercise(Suite& suite, const std::string& kind, unsigned count)
	{
		auto path = "precise-column/" + kind + "/camera_full.spv";
		Words words;
		std::vector<Output> expected;
		for (unsigned i = 0; i < count; ++i)
		{
			auto a = fixture(i);
			for (double x : a)
				words.push_back(std::bit_cast<unsigned>(static_cast<float>(x)));
			expected.push_back(reference(a, i));
		}
		auto emit = [&](bool actual, const Words& values)
		{
			for (unsigned i = 0; i < count; ++i)
				for (unsigned j = 0; j < (expected[i][0] == 0 ? 16u : 1u); ++j)
				{
					auto mode = j == 0 ? "status" : j < 4 ? "C" : j < 7 ? "dC" : "VJP";
					double value = expected[i][j];
					if (actual)
					{
						const auto bits = values.at(16 * i + j);
						value = j == 0 ? double(bits) : double(std::bit_cast<float>(bits));
					}
					std::cout << (actual ? "diff-result" : "diff-expected") << '\t' << path << '\t' << count << '\t'
					          << i << '\t' << mode << '\t' << j << '\t' << value << '\n';
				}
		};
		emit(false, {});
		auto result = suite.run({suite.root / path}, words, 16u * count, count);
		emit(true, result);
	}
	inline void measure(Suite& s)
	{
		constexpr unsigned count = 65536;
		Words input;
		std::vector<Output> values;
		for (unsigned i = 0; i < count; ++i)
		{
			auto a = fixture(1);
			a[0] = double(i % 1024) / 256 - 2;
			a[1] = double(i / 1024) / 32 - 1;
			for (double x : a)
				input.push_back(std::bit_cast<unsigned>(static_cast<float>(x)));
			values.push_back(reference(a, 1));
		}
		for (const auto kind : {"source", "ir"})
			for (const std::string op : {"diagonal", "full", "jvp", "vjp"})
			{
				Pipeline p{s.root / "precise-column" / kind / ("measure_cov_" + op + ".spv")};
				auto width = op == "vjp" ? 9u : 3u;
				auto start = op == "vjp" ? 7u : op == "jvp" ? 4u : 1u;
				unsigned iteration = 0;
				auto pack = [&](Words& in)
				{
					std::ranges::copy(input, in.begin());
				};
				auto check = [&](const Words& out, const Times& t)
				{
					double worst = 0;
					for (unsigned i = 0; i < count; ++i)
						for (unsigned j = 0; j < width; ++j)
						{
							auto error = std::abs(values[i][start + j] - std::bit_cast<float>(out[width * i + j]));
							require(error <= 2.e-5, "covariance error");
							worst = std::max(worst, error);
						}
					std::cout << "cov-time\t" << kind << '\t' << op << '\t' << iteration++ << '\t' << t.setup << '\t'
					          << t.gpu.value_or(-1) << '\t' << t.exchange << '\t' << worst << '\t' << count << '\n';
				};
				s.host.repeat(p, input.size(), width * count, count, {1, 17, pack, check});
				require(iteration == 17, "incomplete covariance timing");
			}
	}
} // namespace gpu_tests::covariance

#include <array>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "almond/math/batch/gaussian_splatting.hpp"
#include "almond/math/numbers/compact.hpp"
#include "cost.hpp"
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
// psapi.h depends on Win32 base declarations.
#include <psapi.h>
#else
#include <unistd.h>
#endif

namespace
{
	using namespace almond::math;
	using batch::gs::Path;
	using batch::gs::transform_centers;
	using Half = numbers::F16;
	using Map = geometry::Affine<float>;
	using Inputs = std::array<std::span<const float>, 3>;
	using Outputs = std::array<std::span<float>, 3>;
	constexpr std::size_t tile = 4096;
	constexpr std::uint32_t seed = 0x4753;
	constexpr unsigned repeats = 11;
	enum class Layout
	{
		soa,
		aos,
		aosoa,
		stride4,
		half_soa
	};

	auto available_bytes() -> std::uint64_t
	{
#if defined(_WIN32)
		MEMORYSTATUSEX m{};
		m.dwLength = sizeof(m);
		return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#elif defined(_SC_AVPHYS_PAGES)
		const auto pages = sysconf(_SC_AVPHYS_PAGES), page_bytes = sysconf(_SC_PAGESIZE);
		return pages > 0 && page_bytes > 0 ? static_cast<std::uint64_t>(pages) * page_bytes : 0;
#else
		return 0;
#endif
	}

	auto working_set() -> std::size_t
	{
#if defined(_WIN32)
		PROCESS_MEMORY_COUNTERS counters{};
		return GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) ? counters.WorkingSetSize : 0;
#else
		return 0;
#endif
	}

	auto transform() -> Map
	{
		Map m{};
		constexpr float coefficients[3][3] = {{.83f, .2f, -.57f}, {-.13f, .64f, .17f}, {.3f, -.9f, .11f}};
		for (std::size_t i = 0; i < 3; i++)
			for (std::size_t j = 0; j < 3; j++)
				m.linear(i, j) = coefficients[i][j];
		m.translation = geometry::Displacement<float>{linalg::make_vec(.25f, .75f, -.1f)};
		return m;
	}

	auto source(std::size_t i, std::size_t j) -> float
	{
		std::uint32_t a = static_cast<std::uint32_t>(i * 3 + j) + seed;
		a ^= a >> 16;
		a *= 0x7feb352d;
		a ^= a >> 15;
		a *= 0x846ca68b;
		a ^= a >> 16;
		return (static_cast<float>(a & 0xffffff) * 0x1p-22f) - 2.f;
	}

	auto inplace() -> bool
	{
		for (auto path : {Path::scalar, Path::automatic, Path::simd})
		{
			std::array<std::array<float, 33>, 3> original{}, expected{};
			for (std::size_t c = 0; c < 3; c++)
				for (std::size_t i = 0; i < 33; i++)
					original[c][i] = source(i, c);
			auto p = transform();
			Inputs in{original[0], original[1], original[2]};
			Outputs out{expected[0], expected[1], expected[2]};
			if (!transform_centers(p, in, out, path))
				return false;
			Outputs alias{original[0], original[1], original[2]};
			if (!transform_centers(p, in, alias, path) || expected != original)
				return false;
			std::swap(alias[0], alias[1]);
			if (transform_centers(p, in, alias, path) || expected != original)
				return false;
		}
		return true;
	}

	struct Quality
	{
		double max_error{}, max_original_error{}, checksum{};
	};
	constexpr const char* path_name(Path path)
	{
		return path == Path::scalar ? "scalar" : path == Path::automatic ? "automatic" : "simd";
	}

	template <Layout layout>
	auto run(std::size_t n, const char* name, Path requested) -> bool
	{
		constexpr bool half = layout == Layout::half_soa, direct = layout == Layout::soa;
		using Input = std::conditional_t<half, Half, float>;
		const auto count = layout == Layout::stride4 ? 4 * n : layout == Layout::aosoa ? 24 * ((n + 7) / 8) : 3 * n;
		const auto block = direct ? 0 : std::min(n, tile);
		const auto bytes = count * sizeof(Input) + 3 * (n + block) * sizeof(float);
		const auto available = available_bytes();
		if ((n >= 10000000 && !available) || (available && bytes > available / 3))
		{
			std::fprintf(stderr, "SKIP n=%zu %s %s, buffer estimate %zu, available %llu\n", n, name,
			             path_name(requested), bytes, static_cast<unsigned long long>(available));
			return false;
		}
		gs_bench::Meter memory;
		std::pmr::vector<Input> input(count, Input{}, &memory);
		std::pmr::vector<float> output(3 * n, 0.f, &memory), scratch(3 * block, 0.f, &memory);
		const auto index = [&](std::size_t i, std::size_t j)
		{
			if constexpr (layout == Layout::aos)
				return i * 3 + j;
			if constexpr (layout == Layout::aosoa)
				return (i / 8) * 24 + j * 8 + i % 8;
			if constexpr (layout == Layout::stride4)
				return i * 4 + j;
			return j * n + i;
		};
		for (std::size_t j = 0; j < 3; j++)
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto x = source(i, j);
				if constexpr (half)
					input[index(i, j)] = numbers::narrow<Half>(x);
				else
					input[index(i, j)] = x;
			}
		const auto map = transform();
		const auto setup_calls = memory.calls;
		Path actual{};
		auto operation = [&]
		{
			// Foreign layouts convert one tile at a time. Include conversion in the timed interval.
			for (std::size_t offset = 0; offset < n; offset += direct ? n : tile)
			{
				const auto len = direct ? n : std::min(tile, n - offset);
				Inputs src{};
				Outputs dst{};
				for (std::size_t j = 0; j < 3; j++)
				{
					if constexpr (direct)
						src[j] = std::span{input}.subspan(j * n, n);
					else
					{
						auto row = std::span{scratch}.subspan(j * block, len);
						for (std::size_t i = 0; i < len; i++)
							row[i] = static_cast<float>(input[index(offset + i, j)]);
						src[j] = row;
					}
					dst[j] = std::span{output}.subspan(j * n + offset, len);
				}
				const auto path = transform_centers(map, src, dst, requested);
				if (!path)
					throw std::runtime_error("invalid layout");
				actual = *path;
			}
		};
		auto check = [&]
		{
			Quality quality{};
			for (std::size_t i = 0; i < n; ++i)
			{
				const auto x = source(i, 0), y = source(i, 1), z = source(i, 2);
				const auto a = static_cast<float>(input[index(i, 0)]), b = static_cast<float>(input[index(i, 1)]),
						   c = static_cast<float>(input[index(i, 2)]);
				for (std::size_t j = 0; j < 3; j++)
				{
					const auto f = [&](double u, double v, double w)
					{
						return map.linear(j, 0) * u + map.linear(j, 1) * v + map.linear(j, 2) * w +
						       map.translation.coordinates()[j];
					};
					const double result = output[j * n + i], reference = f(a, b, c), original = f(x, y, z);
					const double error = std::abs(result - reference);
					if (!std::isfinite(result) || error > 3.e-6 + 3.e-5 * std::abs(reference) ||
					    (!half && reference != original))
						throw std::runtime_error("inconsistent FP32 result or layout");
					quality.max_error = std::max(quality.max_error, error);
					quality.max_original_error = std::max(quality.max_original_error, std::abs(result - original));
					quality.checksum += result * double(1 + (i + 3 * j) % 13);
				}
			}
			return quality;
		};
		operation();
		const auto before = check();
		const unsigned calls = n < 1000 ? 2048 : n < 10000 ? 128 : 1;
		std::array<long long, repeats> times{};
		for (int repeat = -2; repeat < static_cast<int>(repeats); repeat++)
		{
			const auto time = gs_bench::elapsed_ns(
				[&]
				{
					for (unsigned i = 0; i < calls; i++)
						operation();
				});
			if (repeat >= 0)
				times[static_cast<std::size_t>(repeat)] = time;
		}
		const auto after = check();
		const auto rss = working_set();
		if (before.checksum != after.checksum || memory.calls != setup_calls)
			return false;
		const std::size_t read = 3 * n * (sizeof(Input) + (direct ? 0 : sizeof(float))),
						  written = 3 * n * sizeof(float) * (direct ? 1 : 2);
		for (unsigned i = 0; i < repeats; i++)
			std::printf("%zu,%s,%s,%s,%u,%u,%lld,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%llu,%.17g,%.9g,%.9g\n", n, name,
			            path_name(requested), path_name(actual), i, calls, times[i], n * 18, read, written, setup_calls,
			            memory.calls - setup_calls, memory.peak, scratch.size() * sizeof(float), rss,
			            static_cast<unsigned long long>(available), after.checksum, after.max_error,
			            after.max_original_error);
		std::fflush(stdout);
		return true;
	}
} // namespace

int main()
{
	if (!inplace())
		return 2;
	std::puts("rows,layout,request,actual,repeat,calls,total_ns,flops_per_call,read_per_call,write_per_call,setup_pmr_"
	          "calls,hot_pmr_calls,pmr_peak_bytes,scratch_bytes,working_set_bytes,available_before_bytes,checksum,max_"
	          "abs,max_abs_before_rounding");
	bool complete = true;
	for (std::size_t n : {33u, 4096u, 1000000u, 10000000u})
	{
		for (auto path : {Path::scalar, Path::automatic, Path::simd})
			complete &= run<Layout::soa>(n, "soa", path);
		complete &= run<Layout::aos>(n, "aos", Path::automatic);
		complete &= run<Layout::aosoa>(n, "aosoa8", Path::automatic);
		complete &= run<Layout::stride4>(n, "stride4", Path::automatic);
		complete &= run<Layout::half_soa>(n, "soa_f16", Path::automatic);
	}
	return complete ? 0 : 3;
}

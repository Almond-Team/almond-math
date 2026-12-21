#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace batch_lab
{
	enum class Job
	{
		xyz,
		root,
		portable,
		native,
		compare,
		select,
		length,
		normalize,
		sphere,
		unorm8,
		snorm8,
		unorm16,
		snorm16
	};
	template <class T>
	using Rows = std::array<std::array<T, 4>, 3>;
	template <class T>
	struct Work
	{
		std::size_t count;
		std::array<const T*, 4> input;
		std::array<T*, 3> output;
		const bool* mask;
		std::uint32_t* words;
		Rows<T> rows;
		std::array<std::array<T, 4>, 6> planes;
		std::array<T, 6> norms{};
	};
	struct Path
	{
		const char* name;
		std::size_t width;
		void (*f32)(Job, const Work<float>&);
		void (*f64)(Job, const Work<double>&);
		bool hardware_estimate;
		std::size_t packing_width = width > 1 ? width / 2 : 1;
	};
	auto cpp() -> Path;
#ifdef ALMOND_SPECTRAL_CONTROLS
	auto scalar_xyz() -> Path;
#endif
	auto sse2() -> Path;
	auto avx2() -> Path;
	auto highway() -> Path;
	auto highway_avx() -> Path;
	auto highway_wide() -> bool;
	auto highway_dynamic() -> Path;
	auto xsimd_sse() -> Path;
	auto xsimd_avx() -> Path;
	auto xsimd_dynamic() -> Path;
} // namespace batch_lab

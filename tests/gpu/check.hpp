#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <source_location>
#include <stdexcept>
#include <vector>

namespace gpu_tests
{
	using Path = std::filesystem::path;
	using Words = std::vector<std::uint32_t>;

	inline void require(bool condition, std::string message = {},
	                    std::source_location where = std::source_location::current())
	{
		if (!condition)
		{
			throw std::runtime_error(std::string(where.file_name()) + "(" + std::to_string(where.line()) + ") " +
			                         message);
		}
	}
	inline auto read(const Path& path) -> Words
	{
		std::ifstream in(path, std::ios::binary | std::ios::ate);
		auto bytes = static_cast<std::streamoff>(in.tellg());
		require(bytes > 0 && bytes % 4 == 0, path.string());
		Words words(static_cast<std::size_t>(bytes / 4));
		in.seekg(0);
		require(static_cast<bool>(in.read(reinterpret_cast<char*>(words.data()), bytes)), path.string());
		return words;
	}
	void spirv_cases(const Path&);
	void vulkan_cases();
} // namespace gpu_tests

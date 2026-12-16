#pragma once
#include <cstdint>
#include <expected>
#include <span>
#include <string>
namespace almond::math::interop::spirv
{
	[[nodiscard]] auto validate(std::span<const std::uint32_t> words) -> std::expected<void, std::string>;
}

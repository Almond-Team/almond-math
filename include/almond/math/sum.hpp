#pragma once

#include <span>

namespace almond::math
{
	[[nodiscard]] double sum(std::span<const double> values) noexcept;
}

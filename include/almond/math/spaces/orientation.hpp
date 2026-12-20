#pragma once

namespace almond::math::calculus
{
	enum class Orientation
	{
		positive,
		negative
	};
} // namespace almond::math::calculus

namespace almond::math::exterior
{
	using calculus::Orientation;
} // namespace almond::math::exterior

#pragma once

#include <cmath>

#include "almond/math/gpu/fractals.hpp"

namespace almond::math::gpu::fractals
{
	enum class Recurrence
	{
		square,
		conjugate_square,
		phoenix,
		custom
	};
	/// All variants use the same fractal_orbit module and binding layout.
	[[nodiscard]] inline auto bind_formula(Recurrence kind, Word id, Pair z, Pair c, Pair previous = {},
	                                       Pair weight = {}) -> std::expected<Input, Error>
	{
		Input input{};
		switch (kind)
		{
			case Recurrence::square:
				input.map = Map::julia;
				break;
			case Recurrence::conjugate_square:
				input.map = Map::tricorn;
				break;
			case Recurrence::phoenix:
				input.map = Map::phoenix;
				break;
			default:
				return std::unexpected(Error::layout);
		}
		for (auto pair : {z, c, previous, weight})
			if (!std::isfinite(pair.real) || !std::isfinite(pair.imaginary))
				return std::unexpected(Error::layout);
		input.id = id;
		input.channels = 7;
		input.z = z;
		input.c = c;
		input.previous = previous;
		input.weight = weight;
		input.degree = 2;
		input.threshold = 2;
		input.dz = {1, 0};
		input.tolerance = 1e-6f;
		return input;
	}
} // namespace almond::math::gpu::fractals

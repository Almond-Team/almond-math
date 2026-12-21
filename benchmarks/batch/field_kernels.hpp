#pragma once
#include <cstddef>

namespace field_lab
{
	enum class Operation
	{
		sh,
		psh,
		lifting,
		markov,
		mean
	};
	using Kernel = void(Operation, const double*, double*, const double*, std::size_t);
	extern Kernel scalar, planes;
} // namespace field_lab

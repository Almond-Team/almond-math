#include "lab.hpp"

namespace batch_lab
{
	namespace
	{
		// Keep the control scalar. The harness also checks the generated instructions.
		void scalar_transform(Job, const Work<float>& work)
		{
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
			for (std::size_t i = 0; i < work.count; ++i)
			{
				const auto x = work.input[0][i], y = work.input[1][i], z = work.input[2][i];
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
				for (std::size_t axis = 0; axis < 3; ++axis)
				{
					const auto& row = work.rows.at(axis);
					work.output.at(axis)[i] = row[0] * x + row[1] * y + row[2] * z + row[3];
				}
			}
		}
	} // namespace

	auto scalar_xyz() -> Path
	{
		return {"scalar", 1, scalar_transform, nullptr, false};
	}
} // namespace batch_lab

#pragma once

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace almond::math::tests
{
	struct RuntimeCase
	{
		bool (*run)();
		const char* failure;
	};

	inline auto run_cases(std::initializer_list<RuntimeCase> cases) -> int
	{
		auto result = EXIT_SUCCESS;
		for (const auto& test : cases)
		{
			if (!test.run())
			{
				std::fputs(test.failure, stderr);
				result = EXIT_FAILURE;
			}
		}
		return result;
	}
} // namespace almond::math::tests

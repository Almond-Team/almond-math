#pragma once

#include <cstdio>
#include <cstdlib>
#include <exception>
#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
#endif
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
#if defined(_MSC_VER) && defined(_DEBUG)
		// Keep test failures in stderr even in unattended Debug builds.
		for (int kind : {_CRT_ERROR, _CRT_ASSERT})
		{
			_CrtSetReportFile(kind, _CRTDBG_FILE_STDERR);
			_CrtSetReportMode(kind, _CRTDBG_MODE_FILE);
		}
#endif
		auto result = EXIT_SUCCESS;
		for (const auto& test : cases)
		{
			try
			{
				if (test.run())
					continue;
			}
			catch (const std::exception& e)
			{
				std::fprintf(stderr, "Exception: %s\n", e.what());
			}
			catch (...)
			{
				std::fputs("Unknown exception\n", stderr);
			}
			std::fputs(test.failure, stderr);
			result = EXIT_FAILURE;
		}
		return result;
	}
} // namespace almond::math::tests

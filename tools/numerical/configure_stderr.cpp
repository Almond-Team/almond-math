// Link only into the MPFR Autoconf probes. A failed runtime probe must
// report to stderr and return its actual failure status in unattended builds.
#include <crtdbg.h>

namespace
{
	struct ConfigureDiagnostics
	{
		ConfigureDiagnostics() noexcept
		{
			_CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
			_CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
		}
	};
	ConfigureDiagnostics diagnostics;
} // namespace

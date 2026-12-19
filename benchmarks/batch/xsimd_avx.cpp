#include "xsimd_ops.hpp"
namespace batch_lab
{
	auto xsimd_avx() -> Path
	{
		return xsimd_path<xsimd::avx2>("xsimd256");
	}
} // namespace batch_lab

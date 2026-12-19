#include "highway_ops.hpp"
namespace batch_lab
{
	auto highway_avx() -> Path
	{
		static_assert(HighwayOps<float>::width == 8);
		return highway_path("hwy256");
	}
} // namespace batch_lab

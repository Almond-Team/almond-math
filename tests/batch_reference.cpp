#include "batch_reference.hpp"
namespace almond::math::tests::reference
{
	auto affine(const Rows& rows, const Triple& p) noexcept -> Triple
	{
		Triple result{};
		for (std::size_t r = 0; r < 3; ++r)
		{
			const auto& row = rows.at(r);
			// Force scalar rounding and prevent the compiler from packing adjacent rows.
			volatile double sum = row.front() * p.front();
			sum = sum + row.at(1) * p.at(1);
			sum = sum + row.at(2) * p.back();
			result.at(r) = sum + row.back();
		}
		return result;
	}
} // namespace almond::math::tests::reference

#pragma once
#include "../cases/harmonics.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/spectral/sh/rotation.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void sh_rotation_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math;
		using namespace harmonics;
		const auto q = linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(2., -3., 1.), 1.2).value();
		const auto r = lie::SO<3, double>::from_matrix(linalg::to_matrix(q)).value();
		const auto plan = sh::Rotation::make(3, r).value();
		Words in;
		for (unsigned l = 0; l <= 3; ++l)
			for (const auto& d : directions)
			{
				in.push_back(l);
				const auto values = sh::low_basis(d).value();
				for (double x : values)
					in.push_back(std::bit_cast<unsigned>(static_cast<float>(x)));
			}
		const auto count = static_cast<unsigned>(in.size() / 17);
		require(plan.blocks().size() == 84);
		for (double x : plan.blocks())
			in.push_back(std::bit_cast<unsigned>(static_cast<float>(x)));
		const auto out = s.run({dir / "sh_rotation.spv"}, in, count * 17uz, count);
		std::size_t offset = 0;
		for (unsigned l = 0; l <= 3; ++l)
			for (const auto& d : directions)
			{
				s.check({"sh-rotation-status", "order", Rule::category}, offset, 0, out[offset], 0);
				const auto values = sh::low_basis(d).value();
				std::array<double, 16> rotated{};
				plan.apply(*MatrixView<const double>::make(std::span{values}, 16, 1, 1, 1),
				           *MatrixView<double>::make(std::span{rotated}, 16, 1, 1, 1))
					.value();
				const D direction{r.apply(d.coordinates())};
				for (unsigned k = 0; k <= 3; ++k)
					for (int m = -int(k); m <= int(k); ++m)
					{
						const auto id = *sh::index(k, m);
						s.check({"sh-rotation", "Y(Rd)"}, offset + id, k > l ? 0 : rotated[id],
						        std::bit_cast<float>(out[offset + 1 + id]), k > l ? 0 : reference(direction, k, m));
					}
				offset += 17;
			}
	}
} // namespace gpu_tests

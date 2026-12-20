#include "almond/math/gpu/algebra.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace gpu;
		auto pairs() -> bool
		{
			using U = linalg::UnitQuat<float>;
			spin::Spin4<float> s{*U::from_quat({0, 1, 0, 0}), *U::from_quat({0, 0, 1, 0})};
			auto v = pack(s);
			auto opp = pack(s.opposite());
			using Bone = geometry::SkinBone<float, void>;
			auto bone = Bone::make(numbers::DualQuat<float>{{-1, 0, 0, 0}, {0, -1, -2, -3}});
			if (!bone)
				return false;
			auto pair = pack(*bone);
			static_assert(!std::convertible_to<RigidPair, Spin4Pair>);
			return v.left == Float4{0, 1, 0, 0} && v.right == Float4{0, 0, 1, 0} && opp.left == Float4{0, -1, 0, 0} &&
			       opp.right == Float4{0, 0, -1, 0} && pair.real == Float4{-1, 0, 0, 0} &&
			       pair.dual == Float4{0, -1, -2, -3};
		}
	} // namespace
	auto algebra_layout() -> bool
	{
		Tensor234 tensor;
		for (auto layout : {Uint4{16, 5, 1, 36}, Uint4{1, 3, 9, 36}})
		{
			tensor.strides_capacity = layout;
			tensor.values.fill(-1);
			auto v = tensor.view();
			if (!v)
				return false;
			v->at({1, 2, 3}) = 123;
			if (tensor.values[layout[0] == 16 ? 29 : 34] != 123 || std::ranges::count(tensor.values, -1.f) != 35)
				return false;
		}
		tensor.strides_capacity.back() = 34;
		if (tensor.view())
			return false;
		exterior::KVector<VectorSpace<3>, 2, float> b;
		b[0] = 3;
		b[1] = 5;
		b[2] = 6;
		linalg::LinearMap<lie::Coordinates<lie::Motion<3>, void>, VectorSpace<2>, float> jac;
		jac(0, 5) = 5;
		jac(1, 0) = 10;
		auto record = pack<lie::Side::right>(jac);
		return pairs() && pack(b).xy_xz_yz == Float4{3, 5, 6, 0} && record.rows[5] == 5 && record.rows[6] == 10 &&
		       record.side_rows_columns_stride == Uint4{1, 2, 6, 6};
	}
} // namespace almond::math::tests

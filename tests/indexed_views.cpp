#include "almond/math/geometry/attribute_view.hpp"
#include "almond/math/geometry/mesh_view.hpp"
#include "almond/math/topology/complex.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	template <class A>
	concept WritableChannel = requires(A a) { a.write({0}, {1, 1}, 1.); };
	bool indexed_views()
	{
		using namespace geometry;
		std::array<double, 10> x{0, -1, 1, -1, 2, -1, 3, -1, 4, -1};
		auto s = *StridedSpan<const double>::make(std::span<const double>{x}, 5, 2);
		std::array<unsigned, 3> indices{3, 1, 2};
		auto mesh = *MeshView<double>::make(*PointSetView<const double>::from_soa({s, s, s}), std::span{indices});
		auto original = mesh.face_indices(0).value();
		auto snapshot = topology::Complex::snapshot(mesh).value();
		x[6] = 12;
		indices[2] = 0;
		if (snapshot.face(0) != original)
			return false;
		if (original[2] != 2 || mesh.vertex_count() != 5 || mesh.position(5) ||
		    mesh.position(3)->coordinates()[1] != 12 || mesh.face_indices(0)->at(2) != 0)
			return false;
		indices[2] = 6;
		if (mesh.face_indices(0))
			return false;
		std::array<double, 12> uv{0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1};
		using A = AttributeView<fields::Site::corner, double>;
		static_assert(!WritableChannel<AttributeView<fields::Site::corner, const double>>);
		auto data = *StridedSpan<double>::make(std::span{uv}, 6, 2);
		auto channel = A::make(data, {6, 1}).value();
		std::array changes{CornerOrder{0, 1, 2}, CornerOrder{0, 2, 1}};
		return !A::make(data, {5, 1}) && !channel.write({3}, {6, 2}, 7.) && channel.permute(changes, {6, 1}, {6, 2}) &&
		       channel.read({4}, {6, 2}).value() == 5 && uv[9] == -1 && uv[0] == 0 && uv[6] == 3 && uv[10] == 4;
	}
} // namespace almond::math::tests

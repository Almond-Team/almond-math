#include <limits>

#include "almond/math/geometry/tangents.hpp"
#include "tangent_cases.hpp"

namespace almond::math::tests
{
	auto tangent_input() -> bool
	{
		using namespace geometry;
		using fields::Site;
		using Normals = AttributeView<Site::vertex, const Normal<float>>;
		using UVs = AttributeView<Site::corner, const linalg::Vec2<float>>;
		constexpr auto bound = static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4;
		static_assert(tangents::corner_count(bound) && !tangents::corner_count(bound + 1) &&
		              !tangents::corner_count(0));
		std::array<float, 4> x{0, 1, 1, 0}, y{0, 0, 1, 1}, z{};
		const auto channel = [](const auto& values)
		{
			return *StridedSpan<const float>::make(std::span{values}, 4);
		};
		auto points = *PointSetView<const float>::from_soa({channel(x), channel(y), channel(z)});
		std::array<unsigned, 6> ids{0, 1, 2, 0, 2, 3};
		const auto mesh = *MeshView<float>::make(points, std::span{ids});
		std::array<Normal<float>, 4> normals{};
		normals.fill(Normal<float>{linalg::make_vec(0.f, 0.f, 2.f)});
		std::array<linalg::Vec2<float>, 6> uv{};
		uv.at(3) = linalg::make_vec(1.f, 0.f);
		const auto n =
			*Normals::make(*StridedSpan<const Normal<float>>::make(std::span{std::as_const(normals)}, 4), {4, 5});
		const auto t =
			*UVs::make(*StridedSpan<const linalg::Vec2<float>>::make(std::span{std::as_const(uv)}, 6), {6, 5});
		const auto prepare = [&]
		{
			return TangentInput<>::make(mesh, n, t, 5);
		};
		const auto input = prepare();
		if (!input || input->corners().size() != 6 || input->corners()[3].normal[2] != 1 ||
		    input->corners()[3].uv[0] != 1 || input->corners()[0].uv[0] != 0 || TangentInput<>::make(mesh, n, t, 6))
			return false;
		const auto short_uv =
			*UVs::make(*StridedSpan<const linalg::Vec2<float>>::make(std::span{std::as_const(uv)}, 5), {5, 5});
		if (TangentInput<>::make(mesh, n, short_uv, 5))
			return false;
		ids[2] = 9;
		if (prepare() != std::unexpected(TangentError::invalid_index))
			return false;
		ids[2] = 2;
		x[0] = std::numeric_limits<float>::infinity();
		if (prepare() != std::unexpected(TangentError::non_finite))
			return false;
		x[0] = 0;
		uv[2] = linalg::make_vec(1.f, std::numeric_limits<float>::quiet_NaN());
		if (prepare() != std::unexpected(TangentError::non_finite))
			return false;
		uv[2] = {};
		normals[0] = {};
		return prepare() == std::unexpected(TangentError::zero_normal) && input->corners()[0].normal[2] == 1;
	}
} // namespace almond::math::tests

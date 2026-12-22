#pragma once

#include <algorithm>
#include <span>
#include <vector>

#include "../../third_party/mikktspace/mikktspace.h"
#include "almond/math/geometry/tangents.hpp"

namespace almond::math::tests::mikk
{
	// Independent direct call, with both native output callbacks enabled.
	struct Reference
	{
		std::span<const geometry::tangents::Corner> input;
		std::span<geometry::tangents::Result> output;

		static auto self(const SMikkTSpaceContext* c) -> Reference&
		{
			return *static_cast<Reference*>(c->m_pUserData);
		}
		static auto offset(int f, int j) -> std::size_t
		{
			return static_cast<std::size_t>(f * 3 + j);
		}
		auto run(bool full_only = false) -> bool
		{
			SMikkTSpaceInterface methods{};
			methods.m_getNumFaces = [](const SMikkTSpaceContext* c)
			{
				return static_cast<int>(self(c).input.size() / 3);
			};
			methods.m_getNumVerticesOfFace = [](const SMikkTSpaceContext*, int)
			{
				return 3;
			};
			methods.m_getPosition = [](const SMikkTSpaceContext* c, float* p, int f, int j)
			{
				std::ranges::copy(self(c).input[offset(f, j)].position, p);
			};
			methods.m_getNormal = [](const SMikkTSpaceContext* c, float* n, int f, int j)
			{
				std::ranges::copy(self(c).input[offset(f, j)].normal, n);
			};
			methods.m_getTexCoord = [](const SMikkTSpaceContext* c, float* uv, int f, int j)
			{
				std::ranges::copy(self(c).input[offset(f, j)].uv, uv);
			};
			methods.m_setTSpaceBasic = [](const SMikkTSpaceContext* c, const float* t, float sign, int f, int j)
			{
				auto& item = self(c).output[offset(f, j)];
				std::copy_n(t, 3, item.tangent.begin());
				item.sign = sign;
			};
			methods.m_setTSpace =
				[](const SMikkTSpaceContext* c, const float*, const float* b, float s, float v, tbool, int f, int j)
			{
				auto& item = self(c).output[offset(f, j)];
				std::copy_n(b, 3, item.bitangent.begin());
				item.scale_s = s;
				item.scale_t = v;
			};
			if (full_only)
			{
				methods.m_setTSpaceBasic = nullptr;
				methods.m_setTSpace = [](const SMikkTSpaceContext* c, const float* t, const float* b, float s, float v,
				                         tbool positive, int f, int j)
				{
					auto& item = self(c).output[offset(f, j)];
					std::copy_n(t, 3, item.tangent.begin());
					std::copy_n(b, 3, item.bitangent.begin());
					item.scale_s = s;
					item.scale_t = v;
					item.sign = positive ? 1.f : -1.f;
					item.source = geometry::TangentSource::generated;
				};
			}
			SMikkTSpaceContext context{&methods, this};
			return genTangSpaceDefault(&context) != 0;
		}
	};

	template <fields::Site S, class T>
	auto channel(std::span<const T> data)
	{
		return *geometry::AttributeView<S, const T>::make(*StridedSpan<const T>::make(data, data.size()),
		                                                  {data.size(), 1});
	}

	// Each face owns distinct indices. The tangent generator must weld by attributes.
	inline auto grid(unsigned side, bool mirror = false) -> std::vector<geometry::tangents::Corner>
	{
		std::vector<geometry::tangents::Corner> result;
		result.reserve(6uz * side * side);
		for (unsigned j = 0; j < side; ++j)
			for (unsigned i = 0; i < side; ++i)
			{
				auto corner = [&](unsigned x, unsigned y)
				{
					float u = static_cast<float>(x) / static_cast<float>(side);
					const float v = static_cast<float>(y) / static_cast<float>(side);
					const float z = 0.25f * u * v + 0.125f * u * u;
					const float a = -0.25f * (u + v), b = -0.25f * u;
					const float inv = 1.f / std::sqrt(a * a + b * b + 1.f);
					const float px = x == 0 && result.size() % 2 ? -0.f : u;
					if (mirror && i >= side / 2)
						u = 1.f - u;
					result.push_back({result.size(),
					                  {px, v, z},
					                  {a * inv, b * inv, inv},
					                  {u + 0.125f * v * v, v + 0.0625f * u * v}});
				};
				corner(i, j);
				corner(i + 1, j);
				corner(i + 1, j + 1);
				corner(i, j);
				corner(i + 1, j + 1);
				corner(i, j + 1);
			}
		return result;
	}

	struct Square
	{
		using V = linalg::Vec2<float>;
		using N = geometry::Normal<>;
		std::array<float, 4> x{0, 1, 1, 0}, y{0, 0, 1, 1}, z{};
		std::array<unsigned, 6> ids{0, 1, 2, 0, 2, 3};
		std::array<N, 6> normals{};
		std::array<V, 6> uv{};
		Square()
		{
			normals.fill(N{linalg::make_vec(0.f, 0.f, 1.f)});
			for (std::size_t i = 0; i < 6; ++i)
				uv[i] = linalg::make_vec(x[ids[i]], y[ids[i]]);
		}
		auto prepare() const
		{
			auto axis = [](const auto& data)
			{
				return *StridedSpan<const float>::make(std::span{data}, 4);
			};
			const auto points = *geometry::PointSetView<const float>::from_soa({axis(x), axis(y), axis(z)});
			return geometry::TangentInput<>::make(*geometry::MeshView<float>::make(points, std::span{ids}),
			                                      channel<fields::Site::corner, N>(normals),
			                                      channel<fields::Site::corner, V>(uv), 1);
		}
	};
} // namespace almond::math::tests::mikk

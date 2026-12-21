#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include "almond/math/geometry/mesh_view.hpp"

namespace almond::math::topology
{
	using Id = std::size_t;
	using Edge = std::array<Id, 2>;
	using Face = std::array<Id, 3>;
	using Tet = std::array<Id, 4>;
	using Revision = std::uint64_t;
	struct Incidence
	{
		Id id;
		int sign;
	};
	struct Cell
	{
		Tet vertices{};
		int orientation = 1;
		std::vector<Incidence> boundary, cofaces;
	};
	enum class Issue
	{
		dimension,
		index,
		repeat,
		duplicate,
		isolated,
		branch,
		split_fan,
		inconsistent,
		nonorientable,
		not_closed,
		overflow,
		size,
		invalid
	};
	struct Defect
	{
		Issue issue;
		Id degree{}, id{};
	};
	template <class T>
	using Result = std::expected<T, Defect>;
	class Complex
	{
		struct Level
		{
			std::vector<Cell> cells;
			std::map<Tet, Id> lookup;
		};
		std::array<Level, 4> levels_;
		Id dimension_{};
		Revision revision_{};
		Complex() = default;
		static Result<Complex> build(Id count, Id dimension, std::span<const Tet> top);

	public:
		template <Id N>
		requires(N >= 1 && N <= 4)
		static Result<Complex> make(Id count, std::span<const std::array<Id, N>> tops)
		{
			std::vector<Tet> packed(tops.size());
			for (Id i = 0; i < tops.size(); ++i)
				std::copy(tops[i].begin(), tops[i].end(), packed[i].begin());
			return build(count, N - 1, packed);
		}
		static Result<Complex> surface(Id n, std::span<const Face> faces)
		{
			return make<3>(n, faces);
		}
		template <class T, class F, class I>
		static Result<Complex> snapshot(const geometry::MeshView<T, F, I>& mesh)
		{
			std::vector<Face> faces;
			for (Id i = 0; i < mesh.face_count(); ++i)
			{
				auto face = mesh.face_indices(i);
				if (!face)
					return std::unexpected(Defect{Issue::index, 2, i});
				faces.push_back(*face);
			}
			return surface(mesh.vertex_count(), faces);
		}
		auto dimension() const noexcept
		{
			return dimension_;
		}
		auto revision() const noexcept
		{
			return revision_;
		}
		Id count(Id k) const noexcept
		{
			return k < 4 ? levels_[k].cells.size() : 0;
		}
		const Cell& cell(Id k, Id id) const
		{
			return levels_.at(k).cells.at(id);
		}
		Edge edge(Id i) const
		{
			auto v = cell(1, i).vertices;
			return {v[0], v[1]};
		}
		Face face(Id i) const
		{
			auto v = cell(2, i).vertices;
			return {v[0], v[1], v[2]};
		}
		Result<Incidence> find(std::span<const Id> vertices) const;
		Result<Complex> reversed(Id k, Id id) const;
		std::vector<Id> adjacent(Id k, Id id) const;
		std::vector<Id> star(Id k, Id id, Id degree) const;
		std::vector<Id> link(Id k, Id id, Id degree) const;
	};
	struct SurfaceReport
	{
		std::vector<Defect> defects;
		std::vector<Id> vertex_component;
		Id components{};
		std::vector<std::vector<Id>> loops;
		std::vector<Face> corner_order;
		bool orientable() const;
		bool valid() const
		{
			return defects.empty();
		}
	};
	SurfaceReport inspect(const Complex&);
	struct OrientedSurface
	{
		Complex mesh;
		std::vector<Face> corner_order;
	};
	Result<OrientedSurface> orient(const Complex&);
} // namespace almond::math::topology

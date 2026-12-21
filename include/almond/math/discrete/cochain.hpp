#pragma once
#include "almond/math/linalg/sparse/matrix.hpp"
#include "almond/math/topology/chains.hpp"
namespace almond::math::discrete
{
	namespace sp = linalg::sparse;
	using topology::Complex;
	using topology::Id;
	using topology::Relative;
	using topology::Revision;
	using Vec = linalg::Vec3<double>;
	using Positions = std::span<const Vec>;
	enum class Side
	{
		primal,
		dual
	};
	template <Id K, class T = double, Side S = Side::primal>
	class Cochain
	{
		Revision revision_;
		std::vector<T> values_;
		Cochain(Revision revision, std::vector<T> values) : revision_(revision), values_(std::move(values)) {}

	public:
		static constexpr auto degree = K;
		static constexpr auto side = S;
		using Value = T;
		static auto index_degree(const Complex& c)
		{
			return S == Side::primal ? K : c.dimension() - K;
		}
		static auto make(const Complex& c, std::vector<T> values) -> sp::Result<Cochain>
		{
			if (K > c.dimension() || values.size() != c.count(index_degree(c)))
				return std::unexpected(sp::Error::size);
			return Cochain{c.revision(), std::move(values)};
		}
		bool compatible(const Complex& c) const
		{
			return revision_ == c.revision();
		}
		auto revision() const
		{
			return revision_;
		}
		const auto& values() const
		{
			return values_;
		}
		auto add(const Cochain& y) const -> sp::Result<Cochain>
		{
			if (y.revision_ != revision_)
				return std::unexpected(sp::Error::stale);
			auto r = *this;
			for (Id i = 0; i < values_.size(); ++i)
				r.values_[i] = values_[i] + y.values_[i];
			return r;
		}
		auto restrict_to(const Complex& c, const Relative& rel) const -> sp::Result<Cochain>
		{
			if (!compatible(c) || !rel.compatible(c))
				return std::unexpected(sp::Error::stale);
			auto r = *this;
			for (Id i = 0; i < values_.size(); ++i)
				if (rel.excluded(index_degree(c), i))
					r.values_[i] = T{};
			return r;
		}
		auto reorient(const Complex& from, const Complex& to) const -> sp::Result<Cochain>
		{
			if (!compatible(from) || from.dimension() != to.dimension())
				return std::unexpected(sp::Error::stale);
			for (Id k = 0; k <= from.dimension(); ++k)
				if (from.count(k) != to.count(k))
					return std::unexpected(sp::Error::size);
			auto result = values_;
			for (Id k = 0; k <= from.dimension(); ++k)
				for (Id i = 0; i < from.count(k); ++i)
				{
					auto v = from.cell(k, i).vertices;
					auto b = to.find(std::span{v}.first(k + 1));
					if (!b || b->id != i)
						return std::unexpected(sp::Error::stale);
					if (k == index_degree(from) && b->sign < 0)
						result[i] = -result[i];
				}
			return make(to, std::move(result));
		}
		auto pair(const Complex& c, const topology::Chain& chain) const -> sp::Result<T>
		{
			if (!compatible(c))
				return std::unexpected(sp::Error::stale);
			if (chain.size() != values_.size())
				return std::unexpected(sp::Error::size);
			T result{};
			for (Id i = 0; i < chain.size(); ++i)
			{
				if constexpr (std::integral<T>)
					result += values_[i] * chain[i];
				else
					result = result + values_[i] * static_cast<double>(chain[i]);
			}
			return result;
		}
	};
	template <Id K, class T, Side S>
	auto d(const Complex& c, const Cochain<K, T, S>& v, const Relative& rel = {}) -> sp::Result<Cochain<K + 1, T, S>>
	{
		using R = Cochain<K + 1, T, S>;
		if (!v.compatible(c) || !rel.compatible(c))
			return std::unexpected(sp::Error::stale);
		if (K >= c.dimension())
			return std::unexpected(sp::Error::size);
		auto k = R::index_degree(c);
		std::vector<T> values(c.count(k));
		for (Id i = 0; i < values.size(); ++i)
			if (!rel.excluded(k, i))
			{
				auto& cell = c.cell(k, i);
				for (auto [j, sign] : S == Side::primal ? cell.boundary : cell.cofaces)
					if (!rel.excluded(v.index_degree(c), j))
					{
						if (S == Side::dual && (c.dimension() - K) % 2)
							sign = -sign;
						values[i] = sign > 0 ? values[i] + v.values()[j] : values[i] - v.values()[j];
					}
			}
		return R::make(c, std::move(values));
	}
	sp::Result<sp::Matrix> incidence(const Complex&, Id degree, Side side = Side::primal, const Relative& rel = {});
} // namespace almond::math::discrete

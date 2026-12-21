#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "almond/math/linalg/sparse/spectrum.hpp"
namespace almond::math::surface_spectrum
{
	namespace sp = linalg::sparse;
	enum class Cut
	{
		expand,
		shrink,
		reject
	};
	enum class Mass
	{
		lumped,
		consistent
	};
	struct Metric
	{
		std::uint64_t topology, geometry;
		Mass mass;
		bool operator==(const Metric&) const = default;
	};
	struct Band
	{
		std::size_t requested, count;
		double tolerance;
		Metric metric;
	};
	inline auto prefix(const sp::Spectrum& s, std::size_t count, Cut cut, Metric metric) -> sp::Result<Band>
	{
		if (!count || count > s.modes.size() || s.boundaries.size() < 2 || cut > Cut::reject)
			return std::unexpected(sp::Error::size);
		auto right = std::ranges::lower_bound(s.boundaries, count);
		if (right == s.boundaries.end() || right == s.boundaries.begin())
			return std::unexpected(sp::Error::invalid);
		bool unknown = *right == s.modes.size() && (!s.right_confirmed || s.cuts_cluster);
		std::size_t actual = *right;
		if (*right != count || unknown)
		{
			if (cut == Cut::reject)
				return std::unexpected(sp::Error::conflict);
			if (cut == Cut::expand && unknown)
				return std::unexpected(sp::Error::unavailable);
			if (cut == Cut::shrink)
				actual = right[-1];
		}
		return Band{count, actual, s.cluster_tolerance, metric};
	}
	struct Prepared
	{
		sp::Spectrum spectrum;
		Band band;
	};
	inline auto prepare(const sp::Matrix& k, const sp::Matrix& m, sp::SpectralOptions options, Cut cut, Metric metric)
		-> sp::Result<Prepared>
	{
		auto n = options.count;
		for (;;)
		{
			auto s = sp::spectrum(k, m, options);
			if (!s)
				return std::unexpected(s.error());
			auto b = prefix(*s, n, cut, metric);
			if (b)
				return Prepared{std::move(*s), *b};
			if (b.error() != sp::Error::unavailable || options.count >= k.rows())
				return std::unexpected(b.error());
			options.count += std::min(k.rows() - options.count, std::max(std::size_t{1}, options.extra));
		}
	}
	struct Signature
	{
		sp::Vector values;
		Band band;
		double time;
	};
	class Filter
	{
		Band band_;
		sp::Vector weights_;
		Filter(Band b) : band_(b), weights_(b.count) {}

	public:
		auto weights() const& noexcept -> sp::Input
		{
			return weights_;
		}
		auto weights() const&& = delete;
		template <class F>
		static auto make(const sp::Spectrum& s, Band b, F weight) -> sp::Result<Filter>
		{
			if (b.count > s.values.size() || b.tolerance != s.cluster_tolerance ||
			    !std::ranges::binary_search(s.boundaries, b.count) ||
			    (b.count == s.values.size() && (!s.right_confirmed || s.cuts_cluster)))
				return std::unexpected(sp::Error::conflict);
			Filter f(b);
			for (std::size_t j = 1; j < s.boundaries.size() && s.boundaries[j] <= b.count; ++j)
			{
				auto a = s.boundaries[j - 1], z = s.boundaries[j];
				double lambda = 0;
				for (auto i = a; i < z; i++)
					lambda += s.values[i] / double(z - a);
				auto w = weight(std::max(0., lambda));
				if (!std::isfinite(w))
					return std::unexpected(sp::Error::non_finite);
				std::fill_n(f.weights_.data() + a, z - a, w);
			}
			return f;
		}
		static auto heat(const sp::Spectrum& s, Band b, double t) -> sp::Result<Filter>
		{
			if (!(t > 0 && std::isfinite(t)))
				return std::unexpected(sp::Error::invalid);
			return make(s, b,
			            [t](double lambda)
			            {
							return std::exp(-t * lambda);
						});
		}
		auto compress(const sp::Spectrum& s, Metric current, sp::Input x) const -> sp::Result<sp::Vector>
		{
			if (current != band_.metric || s.modes.size() < weights_.size() || s.cluster_tolerance != band_.tolerance)
				return std::unexpected(sp::Error::stale);
			auto c = s.coefficients(x);
			if (!c)
				return std::unexpected(c.error());
			c->resize(weights_.size());
			for (std::size_t i = 0; i < weights_.size(); i++)
				(*c)[i] *= weights_[i];
			return c;
		}
		auto apply(const sp::Spectrum& s, Metric current, sp::Input x) const -> sp::Result<sp::Vector>
		{
			auto c = compress(s, current, x);
			if (!c)
				return std::unexpected(c.error());
			c->resize(s.modes.size());
			return s.reconstruct(*c);
		}
	};
	inline auto hks(const sp::Spectrum& s, Band b, Metric current, double t) -> sp::Result<Signature>
	{
		if (current != b.metric)
			return std::unexpected(sp::Error::stale);
		auto f = Filter::heat(s, b, t);
		if (!f)
			return std::unexpected(f.error());
		sp::Vector result(s.mass.rows());
		for (std::size_t j = 0; j < b.count; j++)
			for (std::size_t i = 0; i < result.size(); ++i)
				result[i] += f->weights()[j] * s.modes[j][i] * s.modes[j][i];
		return Signature{std::move(result), b, t};
	}
	inline auto error(const sp::Spectrum& s, sp::Input x, sp::Input y) -> sp::Result<double>
	{
		if (x.size() != y.size())
			return std::unexpected(sp::Error::size);
		sp::Vector d(x.size());
		for (std::size_t i = 0; i < x.size(); i++)
			d[i] = x[i] - y[i];
		auto z = s.mass.apply(d);
		if (!z)
			return std::unexpected(z.error());
		auto q = sp::dot(d, *z);
		if (!(q >= 0 && std::isfinite(q)))
			return std::unexpected(sp::Error::invalid);
		return std::sqrt(q);
	}
} // namespace almond::math::surface_spectrum

#include "almond/math/interop/exact.hpp"

namespace almond::math::exact
{
	namespace
	{
		auto bits(const BigInt& n) -> std::size_t
		{
			return n == 0 ? 0 : 1 + boost::multiprecision::msb(abs(n));
		}
		auto measure(const Rational& x, Statistics& s, std::size_t limit) -> bool
		{
			s.max_bits = std::max({s.max_bits, bits(numerator(x)), bits(denominator(x))});
			return s.max_bits <= limit;
		}
		auto measure(const Polynomial& p, Statistics& s, std::size_t limit) -> bool
		{
			for (const auto& x : p.coefficients)
				if (!measure(x, s, limit))
					return false;
			return true;
		}
		auto region(const Polynomial& p, const Request& request) -> Range
		{
			if (request.domain)
				return *request.domain;
			const auto limit = cauchy_bound(p).value();
			return {-limit, limit};
		}
		auto multiplicity(const Factorization& f, const Range& r) -> std::size_t
		{
			for (const auto& factor : f.factors)
			{
				const auto& c = factor.polynomial.coefficients;
				const auto a = evaluate(c, r.lower);
				if (r.lower == r.upper ? !a : (a < 0) != (evaluate(c, r.upper) < 0))
					return factor.multiplicity;
			}
			return 0;
		}
		auto closed_count(const Sturm& s, const Range& r) -> std::size_t
		{
			return s.open_count(r.lower, r.upper) + s.root_at(r.lower) + (r.lower != r.upper && s.root_at(r.upper));
		}
		struct Work
		{
			Range interval;
			std::size_t count;
			bool separated_left, separated_right;
		};
		auto sorted(Isolation r) -> Isolation
		{
			std::ranges::sort(r.roots,
			                  [](const Root& a, const Root& b)
			                  {
								  return a.bounds.lower < b.bounds.lower;
							  });
			return r;
		}

		void subdivide(const Factorization& factors, const Sturm& s, const Range& region, const Request& request,
		               Isolation& result)
		{
			const auto& [a, b] = region;
			const auto& limits = request.limits;
			auto& stats = result.statistics;
			auto emit = [&](const Range& r)
			{
				const auto m = multiplicity(factors, r);
				if (!m)
					throw std::logic_error("Root has no square-free factor");
				result.roots.push_back({r, m});
			};
			bool at_left = s.root_at(a), at_right = s.root_at(b);
			if (at_left)
				emit({a, a});
			if (a == b)
				return;
			if (at_right)
				emit({b, b});
			const auto count = s.open_count(a, b);
			++stats.counts;
			if (!count)
				return;
			if (!limits.pending)
			{
				result.status = Status::storage_limit;
				result.unresolved.push_back(region);
				return;
			}
			std::vector<Work> stack{{region, count, !at_left, !at_right}};
			while (!stack.empty())
			{
				stats.max_pending = std::max(stats.max_pending, stack.size());
				auto work = std::move(stack.back());
				stack.pop_back();
				const auto& [lo, hi] = work.interval;
				auto halt = [&](Status reason)
				{
					result.status = reason;
					result.unresolved.push_back(work.interval);
					for (auto& pending : stack)
						result.unresolved.push_back(std::move(pending.interval));
				};
				if (work.count == 1 && work.separated_left && work.separated_right && hi - lo <= request.width)
				{
					emit(work.interval);
					continue;
				}
				if (stats.subdivisions >= limits.subdivisions)
				{
					halt(Status::step_limit);
					return;
				}
				++stats.subdivisions;
				Rational middle = (lo + hi) / 2;
				if (!measure(middle, stats, limits.bits))
				{
					halt(Status::storage_limit);
					return;
				}
				const bool found = s.root_at(middle);
				const auto left = s.open_count(lo, middle);
				++stats.counts;
				const auto right = work.count - left - std::size_t(found);
				if (stack.size() + std::size_t(left > 0) + std::size_t(right > 0) > limits.pending)
				{
					halt(Status::storage_limit);
					return;
				}
				if (found)
					emit({middle, middle});
				// Both children may touch the split. Require an inward step before emitting either closed interval.
				if (right)
					stack.push_back({{middle, hi}, right, !found && !left, work.separated_right});
				if (left)
					stack.push_back({{lo, middle}, left, work.separated_left, !found && !right});
			}
		}
	} // namespace

	auto isolate(const Polynomial& p, const Request& request) -> Isolation
	{
		Isolation result;
		if (request.domain && request.domain->lower > request.domain->upper)
		{
			result.status = Status::invalid_domain;
			return result;
		}
		if (request.width <= 0)
		{
			result.status = Status::invalid_width;
			return result;
		}
		auto n = polynomial::degree(p);
		if (!n)
		{
			result.status = Status::identically_zero;
			return result;
		}
		if (!*n)
			return result;
		auto memory_limit = [&]
		{
			result.status = Status::storage_limit;
			result.unprocessed_domain = true;
			return result;
		};
		const auto limit = request.limits.bits;
		if (*n > request.limits.degree || !measure(p, result.statistics, limit) ||
		    !measure(request.width, result.statistics, limit))
			return memory_limit();
		const auto bounds = region(p, request);
		if (!measure(bounds.lower, result.statistics, limit) || !measure(bounds.upper, result.statistics, limit))
			return memory_limit();
		// Avoid copying arbitrarily long zero padding into the bounded workspace.
		Polynomial trimmed;
		trimmed.coefficients.assign(p.coefficients.begin(),
		                            p.coefficients.begin() + static_cast<std::ptrdiff_t>(*n + 1));
		const auto factors = square_free(std::move(trimmed));
		const auto chain = sturm(factors.radical);
		for (const auto& term : chain.terms)
			if (!measure(term, result.statistics, limit))
				return memory_limit();
		for (const auto& factor : factors.factors)
			if (!measure(factor.polynomial, result.statistics, limit))
				return memory_limit();
		subdivide(factors, chain, bounds, request, result);
		return sorted(std::move(result));
	}

	auto verify(const Polynomial& p, const Request& request, const Isolation& certificate) -> bool
	{
		if (request.width <= 0 || (request.domain && request.domain->lower > request.domain->upper) ||
		    certificate.unprocessed_domain || !certificate.unresolved.empty())
			return false;
		if (!polynomial::degree(p))
			return certificate.status == Status::identically_zero && certificate.roots.empty();
		if (certificate.status != Status::complete)
			return false;
		const auto factors = square_free(p);
		const auto chain = sturm(factors.radical);
		const auto bounds = region(p, request);
		if (closed_count(chain, bounds) != certificate.roots.size())
			return false;
		const Rational* previous = nullptr;
		for (const auto& [range, m] : certificate.roots)
		{
			const auto& [a, b] = range;
			if (!m || a > b || a < bounds.lower || b > bounds.upper || b - a > request.width ||
			    (previous && *previous >= a) || closed_count(chain, range) != 1)
				return false;
			Range witness = range;
			if (chain.root_at(a))
				witness.upper = a;
			if (chain.root_at(b))
				witness.lower = b;
			if (multiplicity(factors, witness) != m)
				return false;
			previous = &b;
		}
		return true;
	}

	auto refine(const Polynomial& p, const Request& original, const Isolation& certificate, const Rational& width)
		-> Isolation
	{
		Isolation result;
		if (width <= 0)
		{
			result.status = Status::invalid_width;
			return result;
		}
		if (!verify(p, original, certificate))
		{
			result.status = Status::invalid_certificate;
			return result;
		}
		if (certificate.roots.empty() || width >= original.width)
			return certificate;
		auto request = original;
		request.width = width;
		for (const auto& root : certificate.roots)
		{
			request.domain = root.bounds;
			request.limits.subdivisions = original.limits.subdivisions - result.statistics.subdivisions;
			auto sub = isolate(p, request);
			auto& stats = result.statistics;
			stats.subdivisions += sub.statistics.subdivisions;
			stats.counts += sub.statistics.counts;
			stats.max_pending = std::max(stats.max_pending, sub.statistics.max_pending);
			stats.max_bits = std::max(stats.max_bits, sub.statistics.max_bits);
			if (sub.status != Status::complete)
			{
				result.status = sub.status;
				result.unresolved.push_back(root.bounds);
			}
			else
			{
				if (sub.roots.size() != 1 || sub.roots[0].multiplicity != root.multiplicity)
					throw std::logic_error("Root refinement mismatch");
				result.roots.push_back(std::move(sub.roots[0]));
			}
		}
		return result;
	}
} // namespace almond::math::exact

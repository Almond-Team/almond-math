#pragma once

#include <algorithm>
#include <numeric>

#include "almond/math/calculus/reverse/rules.hpp"

namespace almond::math::calculus::reverse
{
	enum class Optimization
	{
		none,
		arithmetic
	};

	struct OptimizationReport
	{
		std::size_t recorded{}, identities{}, folded{}, shared{}, bypassed_offsets{}, forward{}, backward{};
	};

	namespace internal
	{
		template <typename T>
		struct Instruction
		{
			std::size_t result, left, right;
			const typename Rule<T>::Custom* function;
			Code code;
			bool binary;
		};

		// Only built-in arithmetic has known purity. Do not inspect or run custom closures.
		template <typename T>
		auto simplify(std::vector<Instruction<T>>& code, std::vector<std::pair<std::size_t, T>>& constants,
		              std::vector<std::size_t>& outputs, std::span<unsigned char> published, OptimizationReport& report)
			-> std::vector<std::size_t>
		{
			const auto count = published.size();
			std::vector<std::size_t> alias(count);
			std::iota(alias.begin(), alias.end(), std::size_t{});
			// Index the constant pool with a one-based offset. Folding may grow it.
			std::vector<std::size_t> literal(count);
			for (std::size_t k = 0; k < constants.size(); ++k)
				literal[constants[k].first] = k + 1;
			auto value_of = [&](std::size_t index)
			{
				return constants[index - 1].second;
			};
			// Flat, open-addressed index into the already compacted instruction prefix.
			std::vector<std::size_t> table(2 * code.size() + 1, code.size());
			std::size_t end = 0;
			for (auto op : code)
			{
				op.left = alias[op.left];
				op.right = alias[op.right];
				auto i = op.result;
				if (op.code == Code::custom || op.code == Code::stop)
				{
					code[end++] = op;
					continue;
				}
				const auto a = literal[op.left], b = literal[op.right];
				if ((op.code == Code::multiply || op.code == Code::divide) && b && value_of(b) == T{1})
				{
					alias[i] = op.left;
					++report.identities;
					continue;
				}
				if (op.code == Code::multiply && a && value_of(a) == T{1})
				{
					alias[i] = op.right;
					++report.identities;
					continue;
				}
				// Keep invalid operations in the executable graph for their original diagnostics.
				if (a && b && (op.code != Code::divide || value_of(b) != 0))
				{
					auto value = Rule<T>::evaluate(op.code, op.function, value_of(a), value_of(b)).value;
					if (std::isfinite(value))
					{
						literal[i] = constants.size() + 1;
						constants.emplace_back(i, value);
						++report.folded;
						continue;
					}
				}
				auto slot = (op.left * 1000003u + op.right * 9176u + static_cast<std::size_t>(op.code)) % table.size();
				while (table[slot] != code.size())
				{
					const auto& prev = code[table[slot]];
					if (prev.code == op.code && prev.left == op.left && prev.right == op.right)
					{
						alias[i] = prev.result;
						++report.shared;
						break;
					}
					slot = (slot + 1) % table.size();
				}
				if (alias[i] == i)
				{
					table[slot] = end;
					code[end++] = op;
				}
			}
			code.resize(end);
			for (auto& output : outputs)
				output = alias[output];

			// Preserve each primal addition (including signed zero) and its rounding.
			// In the pullback d(x +/- literal)/dx is exactly one, so route to x directly.

			for (auto id : outputs)
				published[id] = 1;
			std::iota(alias.begin(), alias.end(), std::size_t{});
			for (const auto& op : code)
			{
				if ((op.code == Code::add || op.code == Code::subtract) && literal[op.right] && !published[op.result])
				{
					alias[op.result] = alias[op.left];
					++report.bypassed_offsets;
				}
			}
			return alias;
		}
	} // namespace internal
} // namespace almond::math::calculus::reverse

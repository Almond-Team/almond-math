#pragma once

#include <map>
#include <string>
#include <vector>

#include "almond/math/fractals/curves.hpp"

namespace almond::math::fractals::recursive
{
	struct LSystem
	{
		std::string axiom;
		std::map<char, std::string> rules;
		double step = 1, angle = 0;
		size_t stack_limit = 128;
		[[nodiscard]] auto expand(unsigned depth, Limits limit) const -> Result<std::string>
		{
			if (depth > limit.depth || axiom.size() > limit.objects)
				return std::unexpected(NumericError::out_of_range);
			auto word = axiom;
			for (unsigned d = 0; d < depth; ++d)
			{
				std::string next;
				for (char c : word)
				{
					auto it = rules.find(c);
					if (it == rules.end())
					{
						if (next.size() == limit.objects)
							return std::unexpected(NumericError::out_of_range);
						next.push_back(c);
					}
					else
					{
						if (it->second.size() > limit.objects - next.size())
							return std::unexpected(NumericError::out_of_range);
						next += it->second;
					}
				}
				if (next == word)
					break;
				word.swap(next);
			}
			return word;
		}
		[[nodiscard]] auto draw(unsigned depth, Limits limit, auto&& sink) const -> Result<Traversal>
		{
			if (!std::isfinite(angle) || !std::isfinite(step))
				return std::unexpected(NumericError::non_finite);
			auto output = expand(depth, limit);
			if (!output)
				return std::unexpected(output.error());
			size_t nesting = 0;
			Traversal t{};
			for (char c : *output)
			{
				if (c == '[' && ++nesting > stack_limit)
					return std::unexpected(NumericError::out_of_range);
				if (c == ']')
				{
					if (!nesting)
						return std::unexpected(NumericError::invalid_argument);
					--nesting;
				}
				if (c == 'F')
					++t.total;
			}
			if (nesting)
				return std::unexpected(NumericError::invalid_argument);
			struct Turtle
			{
				XY p{};
				double heading{};
			};
			Turtle current;
			std::vector<Turtle> stack;
			for (char c : *output)
			{
				switch (c)
				{
					case '[':
						stack.push_back(current);
						break;
					case ']':
						current = stack.back();
						stack.pop_back();
						break;
					case '+':
					case '-':
						current.heading += c == '+' ? angle : -angle;
						if (!std::isfinite(current.heading))
							return std::unexpected(NumericError::out_of_range);
						break;
					case 'F':
					case 'f':
						{
							XY p = current.p;
							current.p =
								p + scale(linalg::make_vec(std::cos(current.heading), std::sin(current.heading)), step);
							if (!detail::finite(current.p))
								return std::unexpected(NumericError::out_of_range);
							if (c == 'F' && !sink(Path{t.emitted++, depth}, Segment{p, current.p}))
								return t;
							break;
						}
					default:
						break;
				}
			}
			return t;
		}
	};
} // namespace almond::math::fractals::recursive

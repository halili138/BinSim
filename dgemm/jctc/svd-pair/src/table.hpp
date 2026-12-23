#pragma once
#include "base.hpp"
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

inline std::string fixed_text(double value, int precision = 6)
{
	std::ostringstream text;
	text << std::fixed << std::setprecision(precision) << value;
	return text.str();
}

inline std::string scientific_text(double value, int precision = 2)
{
	std::ostringstream text;
	text << std::scientific << std::setprecision(precision) << value;
	return text.str();
}

// 计时用固定小数 (秒) 并带单位; 科学计数在毫秒量级不直观.
inline std::string seconds_text(double value)
{
	return fixed_text(value, 6) + " s";
}

struct TextColumn
{
	std::string title;
	size_t width;
};

// Stream rows as they arrive; keep only column widths, never numerical history.
class TextTable
{
	std::ostream& out;
	std::vector<TextColumn> columns;
	bool enabled;

	void header()
	{
		std::ostringstream text;
		for (size_t i = 0; i < columns.size(); ++i)
			text << (i ? " | " : "") << std::setw(columns[i].width) << columns[i].title;
		text << '\n';
		for (size_t i = 0; i < columns.size(); ++i)
			text << (i ? "-+-" : "") << std::string(columns[i].width, '-');
		out << text.str() << '\n';
	}

  public:
	TextTable(std::ostream& stream, const std::string& title, std::vector<TextColumn> layout, bool active = true)
		: out(stream),
		  columns(std::move(layout)),
		  enabled(active)
	{
		if (!enabled)
			return;
		for (auto& column : columns)
			column.width = std::max(column.width, column.title.size());
		out << '\n' << title << '\n';
		header();
	}

	void row(const std::vector<std::string>& values)
	{
		if (!enabled)
			return;
		require(values.size() == columns.size(), "table row has the wrong number of columns");
		bool expanded = false;
		for (size_t i = 0; i < columns.size(); ++i)
			if (values[i].size() > columns[i].width)
			{
				columns[i].width = values[i].size();
				expanded		 = true;
			}
		if (expanded)
			header();
		std::ostringstream text;
		for (size_t i = 0; i < columns.size(); ++i)
			text << (i ? " | " : "") << std::setw(columns[i].width) << values[i];
		out << text.str() << '\n' << std::flush;
	}
};

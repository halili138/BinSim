#pragma once
#include <tomlplusplus/toml.hpp>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

// 配置读取: 相对路径一律相对 TOML 文件所在目录.
struct Settings
{
	toml::table table;
	std::filesystem::path base;

	explicit Settings(const std::string& path)
		: table(toml::parse_file(path)),
		  base(std::filesystem::path(path).parent_path())
	{}

	toml::node_view<const toml::node> at(const std::string& key) const
	{
		return table.at_path(key);
	}

	std::string string(const std::string& key, const std::string& fallback = {}) const
	{
		if (auto v = at(key).value<std::string>())
			return *v;
		if (!fallback.empty())
			return fallback;
		throw std::runtime_error("missing config key: " + key);
	}

	double number(const std::string& key, double fallback) const
	{
		if (auto v = at(key).value<double>())
			return *v;
		return fallback;
	}

	int64_t integer(const std::string& key, int64_t fallback) const
	{
		if (auto v = at(key).value<int64_t>())
			return *v;
		return fallback;
	}

	bool boolean(const std::string& key, bool fallback) const
	{
		auto node = at(key);
		if (!node)
			return fallback;
		if (auto v = node.value<bool>())
			return *v;
		throw std::runtime_error("config key must be a boolean: " + key);
	}

	std::vector<int> bounded_indices(const std::string& key, int limit) const
	{
		const auto node = at(key);
		if (!node)
			return {};
		const auto* values = node.as_array();
		if (!values)
			throw std::runtime_error(key + " must be an integer array");
		std::vector<int> result;
		result.reserve(values->size());
		for (const auto& value : *values)
		{
			const auto index = value.value<int64_t>();
			if (!index || *index < 0 || *index >= limit)
				throw std::runtime_error(key + " contains an out-of-range index");
			result.push_back(int(*index));
		}
		return result;
	}

	std::string path(const std::string& key, const std::string& fallback = {}) const
	{
		return (base / string(key, fallback)).string();
	}
};

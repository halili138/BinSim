#pragma once

#include "base.hpp"
#include <filesystem>
#include <unistd.h>

// Create a unique sibling, so publishing a complete file stays on one filesystem.
struct StagedFile
{
	std::filesystem::path dest, temp;

	explicit StagedFile(std::filesystem::path path) : dest(std::move(path))
	{
		std::string pattern = dest.string() + ".XXXXXX";
		auto fd				= mkstemp(pattern.data());
		require(fd >= 0, "cannot create temporary output beside " + dest.string());
		close(fd);
		temp = pattern;
	}

	StagedFile(const StagedFile&) = delete;

	~StagedFile()
	{
		std::error_code ec;
		std::filesystem::remove(temp, ec);
	}
};

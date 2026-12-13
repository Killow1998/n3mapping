#include "heatmap_input.h"

#include <fstream>
#include <unordered_set>

#include "n3mapping/global_map_cache.h"
#include "n3mapping/localization_atlas.h"
#include "n3mapping/n3map_proto_utils.h"

namespace n3mapping {

bool HeatmapInput::load(const Config &config, LocalizationAtlas &atlas, std::string &error) {
  const auto fail = [&](const char *message) {
    error = message;
    return false;
  };
  N3Map map;
  {
    std::ifstream input(config.map_path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (size <= 0 || static_cast<uint64_t>(size) > defaultPbstreamResourceLimits().max_file_bytes)
      return fail("Cannot read pbstream snapshot within the file size limit");
    std::string bytes(static_cast<std::size_t>(size), '\0');
    if (!input.seekg(0).read(bytes.data(), size)) return fail("Failed to read pbstream snapshot");
    sha256 = LocalizationAtlas::sha256(bytes);
    if (sha256.empty()) return fail("Failed to hash pbstream snapshot");
    if (!decodeN3MapProto(bytes, &map, &error)) return false;
  }
  frame_name = extractPbstreamMetadata(map.metadata()).map_frame;
  std::vector<ParsedKeyframeProto> parsed;
  std::unordered_set<int64_t> ids;
  if (!parseKeyframesFromProto(map, {}, &parsed, &ids, &error)) return false;
  frames.reserve(parsed.size());
  for (const auto &entry : parsed) {
    auto frame = Keyframe::create(entry.id, entry.timestamp, entry.pose_odom, entry.cloud);
    frame->session_id = entry.session_id;
    frame->pose_optimized = entry.pose_optimized;
    frames.push_back(std::move(frame));
  }
  if (frames.empty()) return fail("Map has no keyframes");
  if (config.reloc_atlas_path.empty()) {
    cloud = GlobalMapCache::build(frames, config.global_map_voxel_size);
  } else {
    if (!atlas.loadForMapSha256(sha256, config.reloc_atlas_path, nullptr, &error)) return false;
    cloud = atlas.globalMap();
  }
  return true;
}

}

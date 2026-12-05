#pragma once
#include "n3mapping/config.h"
#include "n3mapping/core/map_save_progress.h"
#include "n3mapping/keyframe.h"
#include "n3mapping/relocalization_place_catalog.h"

namespace n3mapping {
class LocalizationAtlasData;
bool atlasDescriptorsCurrent(const Config& config, const LocalizationAtlasData& data);
void encodeAtlasDescriptors(const Config &config,
                            const std::vector<Keyframe::Ptr> &keyframes,
                            LocalizationAtlasData &data, const MapSaveProgress &progress);
bool decodeAtlasDescriptors(const Config &config,
                            const LocalizationAtlasData &data,
                            RHPDPlaceCache &frames,
                            RHPDPlaceCache &submaps,
                            RHPDHeadingCache &headings,
                            RelocalizationPlaceCatalog &catalog,
                            bool &catalog_ready, std::string *error);
}

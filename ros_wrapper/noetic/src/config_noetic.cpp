#include "n3mapping_noetic/config_noetic.h"
#include "n3mapping/config_fields.h"

namespace n3mapping {

void loadConfigFromNoetic(ros::NodeHandle& node_handle, Config* config) {
    const std::string default_map_save_path = config->map_save_path;
    forEachConfigField(*config, [&](const char* name, auto& value) {
        loadNoeticPrivateParameter(node_handle, name, value);
    });

    if (config->map_save_path.empty()) config->map_save_path = default_map_save_path;
}

}

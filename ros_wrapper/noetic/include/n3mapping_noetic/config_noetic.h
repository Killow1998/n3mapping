#pragma once

#include <ros/ros.h>

#include "n3mapping/config.h"

namespace n3mapping {

template<typename Value>
void loadNoeticPrivateParameter(const ros::NodeHandle& node, const std::string& key, Value& value) {
    node.getParam("n3mapping_node/ros__parameters/" + key, value);
    node.getParam("ros__parameters/" + key, value);
    node.getParam(key, value);
}

void loadConfigFromNoetic(ros::NodeHandle& node_handle, Config* config);

}

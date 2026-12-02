from pathlib import Path
import sys

import yaml
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node

sys.path.insert(0, str(Path(get_package_share_directory("n3mapping")) / "launch"))
from n3_launch import with_visualization

def generate_launch_description():
    package = Path(get_package_share_directory("n3mapping"))
    config = package / "config"
    settings = yaml.safe_load((config / "launch_humble_research.yaml").read_text())
    transport = yaml.safe_load((config / "launch_humble.yaml").read_text())
    node = Node(package="n3mapping", executable="n3mapping_synthetic_relocalization_visualizer",
                name="n3mapping_synthetic_relocalization_visualizer", output="screen",
                arguments=[str(value) for value in settings["synthetic_arguments"]])
    return with_visualization(package, transport["dds_profile"], settings["synthetic_visualization"], node)

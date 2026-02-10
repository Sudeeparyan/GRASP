"""
SUMO Configuration Files Generator
Creates the network and route files for the CAV platoon simulation
Based on Section 4.1 of the research paper
"""

import os
from typing import Optional


def create_sumo_config_directory(base_path: str = "sumo_config"):
    """Create directory for SUMO configuration files"""
    os.makedirs(base_path, exist_ok=True)
    return base_path


def generate_network_file(path: str, road_length: float = 10000.0):
    """
    Generate SUMO network file (.net.xml)
    Creates a single-lane, intersection-free, straight road
    Based on Section 4.1: "infinitely long straight road"

    Args:
        path: Path to save the network file
        road_length: Length of the road in meters (simulating "infinite")
    """
    network_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
SUMO Network Configuration for CAV Platoon Simulation
Based on Section 4.1: Single-lane, intersection-free, infinitely long straight road
No lateral movement (lane changing disabled)
-->
<net version="1.16" junctionCornerDetail="5" limitTurnSpeed="5.50" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/net_file.xsd">

    <location netOffset="0.00,0.00" convBoundary="0.00,0.00,{road_length},0.00" origBoundary="-10000000000.00,-10000000000.00,10000000000.00,10000000000.00" projParameter="!"/>

    <!-- Define edge types -->
    <type id="highway" priority="1" numLanes="1" speed="30.00"/>

    <!-- Junction definitions (start and end points) -->
    <junction id="start" type="dead_end" x="0.00" y="0.00" incLanes="" intLanes="" shape="0.00,1.60 0.00,-1.60"/>
    <junction id="end" type="dead_end" x="{road_length}" y="0.00" incLanes="edge_main_0" intLanes="" shape="{road_length},-1.60 {road_length},1.60"/>

    <!-- Single lane straight road -->
    <edge id="edge_main" from="start" to="end" priority="1" type="highway">
        <lane id="edge_main_0" index="0" speed="30.00" length="{road_length}" shape="0.00,0.00 {road_length},0.00"/>
    </edge>

</net>
"""
    with open(path, "w") as f:
        f.write(network_xml)
    print(f"Network file created: {path}")
    return path


def generate_route_file(
    path: str,
    num_cavs: int = 5,
    initial_velocity: float = 10.0,
    initial_gap: float = 20.0,
    max_velocity: float = 30.0,
    hdv_sigma: float = 0.7,
):
    """
    Generate SUMO route file (.rou.xml)
    Defines vehicle types and platoon configuration
    Based on Section 4.1:
    - HDV: Krauss model with sigma=0.7 (leader, red)
    - CAVs: External control (yellow)
    - Initial velocity: 10 m/s
    - Initial gap: 20 m
    - Max velocity: 30 m/s

    Args:
        path: Path to save the route file
        num_cavs: Number of CAV followers
        initial_velocity: Initial velocity in m/s
        initial_gap: Initial gap between vehicles in meters
        max_velocity: Maximum velocity in m/s
        hdv_sigma: Krauss model sigma parameter for HDV
    """
    # Calculate initial positions (leader at front)
    # Leader HDV position (furthest ahead)
    leader_pos = (num_cavs + 1) * initial_gap + 100  # Extra 100m buffer from start

    # CAV positions (following the leader)
    cav_positions = []
    for i in range(num_cavs):
        cav_positions.append(leader_pos - (i + 1) * initial_gap)

    route_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
SUMO Route Configuration for CAV Platoon Simulation
Based on Section 4.1:
- 6 vehicles total: 1 HDV leader + 5 CAV followers
- HDV: Krauss model, sigma={hdv_sigma} (high randomness)
- Initial velocity: {initial_velocity} m/s
- Initial gap: {initial_gap} m
- Max velocity: {max_velocity} m/s
- Acceleration range: [-3, 3] m/s²
-->
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">

    <!-- Vehicle Types -->
    
    <!-- HDV Type: Uses Krauss car-following model (Section 4.1) -->
    <vType id="HDV" 
           accel="3.0" 
           decel="3.0" 
           sigma="{hdv_sigma}" 
           length="5.0" 
           minGap="2.5" 
           maxSpeed="{max_velocity}" 
           speedFactor="1.0"
           color="1,0,0"
           carFollowModel="Krauss"/>
    
    <!-- CAV Type: Controlled by external API (MAPPO agent) -->
    <vType id="CAV" 
           accel="3.0" 
           decel="3.0" 
           sigma="0.0" 
           length="5.0" 
           minGap="2.5" 
           maxSpeed="{max_velocity}" 
           speedFactor="1.0"
           color="1,1,0"
           carFollowModel="Krauss"/>

    <!-- Route definition -->
    <route id="platoon_route" edges="edge_main"/>

    <!-- Vehicle Definitions -->
    
    <!-- Leader HDV (vehx in paper) - Red -->
    <vehicle id="vehx" type="HDV" route="platoon_route" depart="0" departPos="{leader_pos}" departSpeed="{initial_velocity}">
        <param key="has.driverstate.device" value="true"/>
    </vehicle>

"""

    # Add CAV definitions (veh0 to veh4 in paper)
    for i in range(num_cavs):
        route_xml += f"""    <!-- CAV {i} (veh{i} in paper) - Yellow -->
    <vehicle id="veh{i}" type="CAV" route="platoon_route" depart="0" departPos="{cav_positions[i]}" departSpeed="{initial_velocity}"/>

"""

    route_xml += """</routes>
"""

    with open(path, "w") as f:
        f.write(route_xml)
    print(f"Route file created: {path}")
    return path


def generate_sumo_config(
    path: str,
    net_file: str = "corridor.net.xml",
    route_file: str = "platoon.rou.xml",
    step_length: float = 0.1,
    simulation_end: float = 60.0,
):
    """
    Generate SUMO configuration file (.sumocfg)
    Based on Section 4.1:
    - Step size: 0.1 seconds
    - Duration: 60 seconds

    Args:
        path: Path to save the config file
        net_file: Network file name
        route_file: Route file name
        step_length: Simulation step length in seconds
        simulation_end: Simulation end time in seconds
    """
    config_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
SUMO Configuration for CAV Platoon Simulation
Based on Section 4.1:
- Step size: {step_length} seconds
- Duration: {simulation_end} seconds
-->
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">

    <input>
        <net-file value="{net_file}"/>
        <route-files value="{route_file}"/>
    </input>

    <time>
        <begin value="0"/>
        <end value="{simulation_end}"/>
        <step-length value="{step_length}"/>
    </time>

    <processing>
        <time-to-teleport value="-1"/>
        <collision.action value="warn"/>
        <collision.mingap-factor value="0"/>
    </processing>

    <report>
        <verbose value="false"/>
        <no-step-log value="true"/>
    </report>

</configuration>
"""
    with open(path, "w") as f:
        f.write(config_xml)
    print(f"SUMO config file created: {path}")
    return path


def generate_all_sumo_files(
    base_path: str = "sumo_config",
    num_cavs: int = 5,
    initial_velocity: float = 10.0,
    initial_gap: float = 20.0,
    max_velocity: float = 30.0,
    hdv_sigma: float = 0.7,
    step_length: float = 0.1,
    simulation_end: float = 60.0,
    road_length: float = 10000.0,
):
    """
    Generate all SUMO configuration files

    Returns:
        dict: Paths to all generated files
    """
    # Create directory
    create_sumo_config_directory(base_path)

    # Generate files
    net_file = os.path.join(base_path, "corridor.net.xml")
    route_file = os.path.join(base_path, "platoon.rou.xml")
    config_file = os.path.join(base_path, "simulation.sumocfg")

    generate_network_file(net_file, road_length)
    generate_route_file(
        route_file, num_cavs, initial_velocity, initial_gap, max_velocity, hdv_sigma
    )
    generate_sumo_config(
        config_file, "corridor.net.xml", "platoon.rou.xml", step_length, simulation_end
    )

    return {
        "network": net_file,
        "route": route_file,
        "config": config_file,
        "base_path": base_path,
    }


if __name__ == "__main__":
    # Generate default SUMO files
    files = generate_all_sumo_files()
    print(f"\nGenerated files: {files}")

#!/usr/bin/env python3
"""
spawn_objects.py
Spawns a box and a cylinder in Gazebo for ICGNet grasping tests. 

=== ONLY SPAWNS 1-2 OBJECTS + TABLE ===

Run after launching icgnet_demo.launch.

Usage:
    python3.8 spawn_objects.py
    python3.8 spawn_objects.py --seed 42   # for reproducibility
"""

import rospy      # ROS Python APi
import argparse   # command line arg (--seed)
import random     # rng for pos
from gazebo_msgs.srv import SpawnModel, DeleteModel     # gazebo service
from geometry_msgs.msg import Pose, Point, Quaternion   # pos/ori

# ---------------------------------------------------------------
# Object dimensions — sized to fit Franka gripper (max 0.08m)
# ---------------------------------------------------------------
BOX_SIZE     = (0.06, 0.06, 0.12)   # x, y, z in metres
CYL_RADIUS   = 0.03                  # metres
CYL_HEIGHT   = 0.12                  # metres
TABLE_HEIGHT = 0.01

# ---------------------------------------------------------------
# Spawn area — inside workspace bounds
# x: 0.15 - 0.45  (in front of robot, not too far)
# y: -0.20 - 0.20 (centered, not too wide)
# z: half the object height (resting on floor/table surface)
# ---------------------------------------------------------------
X_RANGE = (0.15, 0.45)    # forward from robot base
Y_RANGE = (-0.1, 0.1)   # left/right 
MIN_SEPARATION = 0.15     # metres — minimum distance between objects


def box_sdf(name, size):  
    # inertial = mass & moment of inertia
    # collision = shape used for collision 
    # visual = shape rendered on screen (red box, blue cylinder)
    # ambient = RGB values

    # """Generate SDF string for a box."""
    x, y, z = size
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{name}">
    <static>false</static>
    <link name="link">
      <inertial>
        <mass>0.2</mass>
        <inertia>
          <ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><box><size>{x} {y} {z}</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><box><size>{x} {y} {z}</size></box></geometry>
        <material>
          <ambient>0.8 0.2 0.2 1</ambient>
          <diffuse>0.8 0.2 0.2 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""


def cylinder_sdf(name, radius, height):
    # """Generate SDF string for a cylinder."""
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{name}">
    <static>false</static>
    <link name="link">
      <inertial>
        <mass>0.2</mass>
        <inertia>
          <ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><cylinder><radius>{radius}</radius><length>{height}</length></cylinder></geometry>
      </collision>
      <visual name="visual">
        <geometry><cylinder><radius>{radius}</radius><length>{height}</length></cylinder></geometry>
        <material>
          <ambient>0.2 0.2 0.8 1</ambient>
          <diffuse>0.2 0.2 0.8 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

def table_sdf():
    return """<?xml version="1.0"?>
<sdf version="1.6">
  <model name="grasp_table">
    <static>true</static>
    <link name="link">
      <collision name="collision">
        <geometry><box><size>0.3 0.3 0.05</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><box><size>0.3 0.3 0.05</size></box></geometry>
        <material><ambient>0.6 0.4 0.2 1</ambient></material>
      </visual>
    </link>
  </model>
</sdf>"""


def random_pose(z_height, rng):
    # random x y position
    """Generate a random pose within the spawn area."""
    pose = Pose()
    pose.position.x = rng.uniform(*X_RANGE)
    pose.position.y = rng.uniform(*Y_RANGE)
    pose.position.z = z_height
    pose.orientation = Quaternion(0, 0, 0, 1)  # no rotation
    return pose


def poses_too_close(p1, p2, min_dist):  # checks if the objects are too close
    """Check if two poses are too close together."""
    dx = p1.position.x - p2.position.x
    dy = p1.position.y - p2.position.y
    return (dx**2 + dy**2) ** 0.5 < min_dist


def delete_existing(delete_srv, names):
    """Delete objects if they already exist in Gazebo."""
    for name in names:
        try:
            delete_srv(name)
            rospy.loginfo(f"Deleted existing object: {name}")
        except Exception:
            pass  # object didn't exist, that's fine


def main():
    parser = argparse.ArgumentParser(description='Spawn objects for ICGNet grasping test')  
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible placement (default: 42)')
    args = parser.parse_args()

    rospy.init_node('spawn_objects')
    rng = random.Random(args.seed)  # seed argument for rng 

    rospy.loginfo(f"Spawning objects with seed={args.seed}")

    # Wait for Gazebo spawn service
    rospy.loginfo("Waiting for Gazebo spawn service...")
    rospy.wait_for_service('/gazebo/spawn_sdf_model')
    rospy.wait_for_service('/gazebo/delete_model')

    spawn_srv  = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)  # service: spawn objects
    delete_srv = rospy.ServiceProxy('/gazebo/delete_model', DeleteModel)    # service: delete objects

    # Delete any existing objects from previous runs
    delete_existing(delete_srv, ['grasp_box', 'grasp_cylinder','grasp_table']) 

    # Generate non-overlapping poses
    box_z = TABLE_HEIGHT + BOX_SIZE[2] / 2.0    # 0.02 + 0.06 = 0.08m
    cyl_z = CYL_HEIGHT / 2.0     # 0.02 + 0.06 = 0.08m

    box_pose = random_pose(box_z, rng)

    # Ensure cylinder is not too close to box
    # max_attempts = 20
    # for attempt in range(max_attempts):
    #     cyl_pose = random_pose(cyl_z, rng)
    #     if not poses_too_close(box_pose, cyl_pose, MIN_SEPARATION):
    #         break
    #     if attempt == max_attempts - 1:
    #         rospy.logwarn("Could not find non-overlapping positions, using defaults")
    #         cyl_pose.position.x = box_pose.position.x
    #         cyl_pose.position.y = box_pose.position.y + 0.20

    # Spawn table (centered on spawn area)
    # table_pose = Pose()
    # table_pose.position.x = 0.3   # center of X_RANGE (0.15-0.45)
    # table_pose.position.y = 0.00   # center of Y_RANGE
    # table_pose.position.z = TABLE_HEIGHT / 2.0
    # table_pose.orientation = Quaternion(0, 0, 0, 1)
    # spawn_srv('grasp_table', table_sdf(), '', table_pose, 'world')
    # rospy.loginfo("Table spawned")

    # Spawn box (red)
    rospy.loginfo(f"Spawning box at x={box_pose.position.x:.2f} y={box_pose.position.y:.2f}")
    spawn_srv(
        model_name='grasp_box',
        model_xml=box_sdf('grasp_box', BOX_SIZE),
        robot_namespace='',
        initial_pose=box_pose,
        reference_frame='world'
    )
    rospy.loginfo("Box spawned (red)")

    # Spawn cylinder (blue)
    # rospy.loginfo(f"Spawning cylinder at x={cyl_pose.position.x:.2f} y={cyl_pose.position.y:.2f}")
    # spawn_srv(
    #     model_name='grasp_cylinder',
    #     model_xml=cylinder_sdf('grasp_cylinder', CYL_RADIUS, CYL_HEIGHT),
    #     robot_namespace='',
    #     initial_pose=cyl_pose,
    #     reference_frame='world'
    # )
    # rospy.loginfo("Cylinder spawned (blue)")

    rospy.loginfo("Done. Objects are in the scene.")
    rospy.loginfo("Next: rosservice call /icgnet/compute_grasps")


if __name__ == '__main__':
    main()

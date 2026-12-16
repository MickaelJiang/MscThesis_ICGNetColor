#!/usr/bin/env python3
"""
Executor Node — ROS1
Subscribes to /icgnet/grasp_poses.
On service call, executes the best available grasp using Anders/Marcin Robot class.
"""

import sys
import os
import rospy
import numpy as np

from geometry_msgs.msg import PoseArray             # import PoseArray topic from icgnet node (grasp poses)
from std_srvs.srv import Trigger, TriggerResponse   # import trigger service for inference
import tf.transformations as tf_trans               # math for transform

# Add Anders/Marcin klemol_planner to Python path
KLEMOL_PATH = os.path.join(
    os.path.expanduser('~'),
    'Mickael/catkin_ws/src/panda_trajectory_planning',
    'catkin_ws/src/klemol_planner'
)
sys.path.insert(0, KLEMOL_PATH)

from klemol_planner.environment.robot_model import Robot        # class Robot
from klemol_planner.goals.point_with_orientation import PointWithOrientation    # used to convert icgnet output to correct format for the node

# How far above the object to start the approach (metres)
PRE_GRASP_OFFSET = 0.10

# Drop zone coordinates
DROP_ZONE = np.array([0.4, 0.65, 0])


class ExecutorNode:
    def __init__(self):
        rospy.init_node('executor_node')    
        rospy.loginfo("ExecutorNode: starting...")

        # --- Initialize robot (connects to MoveIt) ---
        self.robot = Robot()        # creates robot object to connect to MoveIt's move_group
        rospy.loginfo("ExecutorNode: robot connected.")

        # --- Set end-effector --- 
        self.robot.group.set_end_effector_link('panda_hand_tcp')    # update end-effector to actual gripper and not panda_link8
        rospy.loginfo(f"End effector: {self.robot.group.get_end_effector_link()}")

        # --- Storage for latest grasp poses ---
        self.latest_grasps = None  # PoseArray from icgnet_node 

        # --- Subscriber: grasp poses from ICGNet node ---
        rospy.Subscriber('/icgnet/grasp_poses', PoseArray, self.grasps_callback)    # Executor node subscribes to latest grasp poses

        # --- Service: trigger grasp execution ---
        self.service = rospy.Service(       # service with trigger to start the grasping
            '/icgnet/execute_grasp', Trigger, self.execute_grasp_callback
        )

        # Move robot to home position at startup
        rospy.loginfo("ExecutorNode: moving to home position...")   
        self.robot.move_to_joint_config(
            [0, -0.785, 0, -2.356, 0, 1.571, 0.785]         # home position of manipulator - Anders/Marcin's setup 
            # [-0.7, -0.785, 0, -2.356, 0.4, 1.571, 0.785]    # home position of manipulator - close to ICGNet's pos + ori
        )

        rospy.loginfo("ExecutorNode: ready. Call /icgnet/execute_grasp to execute.")
        rospy.spin()

    # ------------------------------------------------------------------
    # Grasp callback — just stores latest poses
    # ------------------------------------------------------------------
    def grasps_callback(self, msg):
        self.latest_grasps = msg        
        rospy.loginfo(f"ExecutorNode: received {len(msg.poses)} grasp candidates")

    # ------------------------------------------------------------------
    # Execute callback — tries each grasp until one succeeds
    # ------------------------------------------------------------------
    def execute_grasp_callback(self, req):
        if self.latest_grasps is None or len(self.latest_grasps.poses) == 0:
            rospy.logwarn("ExecutorNode: no grasp poses available.")
            return TriggerResponse(success=False, message="No grasps available")

        rospy.loginfo("ExecutorNode: attempting grasp execution...")

        # Open gripper before approaching
        self.robot.open_gripper()   # Open gripper before grasping

        # Try each grasp candidate (already sorted best-first by icgnet_node)
        for i, pose in enumerate(self.latest_grasps.poses):
            rospy.loginfo(f"ExecutorNode: trying grasp {i+1}/{len(self.latest_grasps.poses)}")

            success = self.execute_single_grasp(pose)
            if success:
                rospy.loginfo(f"ExecutorNode: grasp {i+1} succeeded!")
                return TriggerResponse(success=True, message=f"Grasp {i+1} succeeded")
            else:
                rospy.logwarn(f"ExecutorNode: grasp {i+1} failed, trying next...")
                # Return to home between attempts
                self.robot.move_to_joint_config(
                    [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
                )
                self.robot.open_gripper()

        rospy.logerr("ExecutorNode: all grasps failed.")
        return TriggerResponse(success=False, message="All grasps failed")

    # ------------------------------------------------------------------
    # Execute a single grasp
    # ------------------------------------------------------------------
    def execute_single_grasp(self, pose):
        try:
            x, y, z = pose.position.x, pose.position.y, pose.position.z
            q = [pose.orientation.x, pose.orientation.y,
                pose.orientation.z, pose.orientation.w]
            roll, pitch, yaw = tf_trans.euler_from_quaternion(q)

            rospy.loginfo(f"ExecutorNode: moving to grasp x={x:.3f} y={y:.3f} z={z:.3f}")
            target = PointWithOrientation(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw)
            self.robot.move_to_pose_planner(target)

            rospy.loginfo("ExecutorNode: closing gripper...")
            self.robot.close_gripper()
            rospy.sleep(1.0)

            lift = PointWithOrientation(x=x, y=y, z=z+0.20, roll=roll, pitch=pitch, yaw=yaw)
            self.robot.move_to_pose_planner(lift)

            drop = PointWithOrientation(x=float(DROP_ZONE[0]), y=float(DROP_ZONE[1]),
                                        z=z+0.20, roll=roll, pitch=pitch, yaw=yaw)
            self.robot.move_to_pose_planner(drop)
            self.robot.open_gripper()
            rospy.sleep(0.5)
            self.robot.move_to_joint_config([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
            return True

        except Exception as e:
            rospy.logerr(f"ExecutorNode: {e}")
            return False
    # def execute_single_grasp(self, pose):
    #     try:
    #         # Extract position and orientation from pose message
    #         x = pose.position.x
    #         y = pose.position.y
    #         z = pose.position.z
    #         q = [pose.orientation.x, pose.orientation.y,
    #              pose.orientation.z, pose.orientation.w]

    #         # Convert quaternion to euler angles for PointWithOrientation
    #         euler = tf_trans.euler_from_quaternion(q)   # ICGNet outputs quaternions -> convert to euler angles
    #         roll, pitch, yaw = euler
    #         rospy.loginfo(f"Executing grasp at x={x:.3f} y={y:.3f} z={z:.3f} "  
    #           f"roll={roll:.3f} pitch={pitch:.3f} yaw={yaw:.3f}")   # debugging: print graps pos & orientation
            
    #         # Get gripper z-axis (approach direction in world frame)
    #         R = tf_trans.quaternion_matrix(q)[:3, :3]
    #         gripper_z = R[:, 2]

    #         # --- Get pre-grasp pos ---
    #         pre_grasp_pos = np.array([x, y, z]) - PRE_GRASP_OFFSET * gripper_z
    #         pre_grasp_pos[2] = max(float(pre_grasp_pos[2]), 0.15)  # never go below 15cm

    #         pre_grasp = PointWithOrientation(
    #             x=float(pre_grasp_pos[0]),
    #             y=float(pre_grasp_pos[1]),
    #             z=float(pre_grasp_pos[2]),
    #             roll=roll, pitch=pitch, yaw=yaw
    #         )
    #         rospy.loginfo(f"ExecutorNode: pre-grasp at "
    #                     f"x={pre_grasp_pos[0]:.3f} "
    #                     f"y={pre_grasp_pos[1]:.3f} "
    #                     f"z={pre_grasp_pos[2]:.3f}")
    #         success = self.robot.move_to_pose_planner(pre_grasp)
    #         if not success:
    #             rospy.logwarn("ExecutorNode: pre-grasp failed.")
    #             return False

    #         # --- Determine target grasp pos ---
    #         target = PointWithOrientation(
    #             x=x, y=y, z=z,
    #             roll=roll, pitch=pitch, yaw=yaw
    #         )
    #         rospy.loginfo("ExecutorNode: moving to grasp pose...")  
                    
    #         # -- Moving to target grasp pos from pre-grasp

    #         success = self.robot.move_cartesian(target)
    #         if not success:
    #             rospy.logwarn("ExecutorNode: move to grasp failed.")    # report success or failure
    #             return False

    #         # --- Close gripper ---
    #         rospy.loginfo("ExecutorNode: reached grasp pose — closing gripper...")
    #         result_gripper = self.robot.close_gripper()
    #         rospy.loginfo(f"ExecutorNode: gripper close result: {result_gripper}")
    #         rospy.sleep(1.0)  # wait for gripper to close; (1.0) = 1 second

    #         # --- Lift object ---
    #         lift_target = PointWithOrientation(
    #             x=x, y=y, z=z + 0.20,  # lift 20cm
    #             roll=roll, pitch=pitch, yaw=yaw     # keep RPY orientation when lifting to keep object in same rot & orientation. 
    #         )
    #         rospy.loginfo("ExecutorNode: lifting object...")
    #         self.robot.move_to_pose_planner(lift_target)

    #         # --- Move object to drop zone ---

    #         return True

    #     except Exception as e:
    #         rospy.logerr(f"ExecutorNode: grasp execution error: {e}")
    #         return False


if __name__ == '__main__':
    ExecutorNode()

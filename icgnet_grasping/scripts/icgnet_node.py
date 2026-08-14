#!/usr/bin/env python3
"""
ICGNet Node — ROS1
Subscribes to point cloud and color image.
On service call, runs ICGNet inference and publishes grasp poses. 
"""

import sys              
import os               
import rospy            # ROS1 Python API
import numpy as np      # numerical arrays - for pointclouds (numpy arrays) 
import message_filters  # sync topics by timestamps 
import traceback        # log or display detailed error information

from sensor_msgs.msg import PointCloud2, Image      # message for pointcloud, image aka camera data
from geometry_msgs.msg import PoseArray, Pose       # message for pose and grasping
from std_srvs.srv import Trigger, TriggerResponse   # standard service, on/off trigger
import sensor_msgs.point_cloud2 as pc2              # helper - convert PointCloud2 -> numpy
import tf.transformations as tf_trans               # math for quaternion, rot matrix, euler, transform
import tf2_ros                                      # tf tree lookup - where is the camera relative to the world
from visualization_msgs.msg import Marker           # Used to vizualize workspace bounds

# Add icg_net repo to Python path
ICGNET_REPO = os.path.join(os.path.dirname(__file__), '..', 'src', 'icg_net')   # will add the icgnet path later
sys.path.insert(0, os.path.abspath(ICGNET_REPO))

# ICGNet imports — needs torch, MinkowskiEngine, open3d installed
from icg_net.icg_net import get_model               # NN model
from icg_net.utils.grasps import decode_grasp_poses # converts raw output to pose
import torch 

# Paths — update checkpoint when switching to HPC-trained model
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')   # adds ICGNet model's training checkpoint
CONFIG_PATH    = os.path.join(CHECKPOINT_DIR, 'config.yaml')                    # adds config 

# Workspace bounds — crop point cloud before feeding to ICGNet
WORKSPACE = {
    'x_min': 0.25, 'x_max': 1.05,      # adjustable, have to check the simulation. Maybe add color bounds?
    'y_min': -0.50, 'y_max': 0.50,
    'z_min': 0.01,  'z_max': 0.60,
}

# For color implementation
USE_COLOR = False

class ICGNetNode:
    def __init__(self):
        rospy.init_node('icgnet_node')              # registers ros node named icgnet_node
        rospy.loginfo("ICGNetNode: starting...")    # just a log message or print

        # --- Device: use GPU if available, else CPU ---
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'    # use CPU if GPU not available
        rospy.loginfo(f"ICGNetNode: using device: {self.device}")       # prints which is used (GPU/CPU)

        # --- Load ICGNet model once at startup ---
        rospy.loginfo("ICGNetNode: loading model from " + CONFIG_PATH)  # prints path where model is loaded from
        self.model = get_model(CONFIG_PATH, device=self.device)         # loads model from CONFIG_PATH
        self.model.eval()                                               # puts PyTorch in inference mode
        rospy.loginfo("ICGNetNode: model loaded.")

        # --- Storage for latest camera messages ---
        self.latest_cloud = None  # PointCloud2 — used for inference
        self.latest_color = None  # Image — stored, not used until color fusion enabled

        # --- TF: needed to transform point cloud to world frame ---
        self.tf_buffer   = tf2_ros.Buffer()                             # Set up TF buffer 
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)    # TF listener - continuously listens to TF tree

        # --- Synchronized subscribers: depth + color ---
        depth_sub = message_filters.Subscriber('/camera/depth/points', PointCloud2) # subscribes to PointCloud2 (Depth)
        color_sub = message_filters.Subscriber('/camera/color/image_raw', Image)    # subscribes to Image (RGB)
        self.sync = message_filters.ApproximateTimeSynchronizer(                    # Only callback when depth + color arrive within 100ms (What affects this)
            [depth_sub, color_sub], queue_size=5, slop=0.1
        )
        self.sync.registerCallback(self.camera_callback)

        # --- Publisher: grasp poses for executor node ---
        self.grasp_pub = rospy.Publisher(                   # Publishes to grasp_poses
            '/icgnet/grasp_poses', PoseArray, queue_size=1
        )

        # --- Workspace marker ---
        self.workspace_pub = rospy.Publisher('/icgnet/workspace_marker', Marker, queue_size=1, latch=True)
        rospy.sleep(0.5)  # wait for publisher to register
        self.publish_workspace_marker()

        # --- Service: trigger inference on demand ---
        self.service = rospy.Service(                       # Wait for user input (trigger) ?
            '/icgnet/compute_grasps', Trigger, self.compute_grasps_callback
        )
        rospy.loginfo("ICGNetNode: ready. Call /icgnet/compute_grasps to run inference.")   # this is the trigger call

        rospy.spin()    # keeps the class running until I exit it

    # ------------------------------------------------------------------
    # Camera callback — just stores latest messages, does NOT run inference
    # ------------------------------------------------------------------
    def camera_callback(self, depth_msg, color_msg):    
        self.latest_cloud = depth_msg
        self.latest_color = color_msg  # ready for color fusion later

    # ------------------------------------------------------------------
    # Service callback — runs inference when triggered
    # ------------------------------------------------------------------
    def compute_grasps_callback(self, req):                                 # main inference pipeline
        if self.latest_cloud is None:
            rospy.logwarn("ICGNetNode: no point cloud received yet.")
            return TriggerResponse(success=False, message="No point cloud received")

        rospy.loginfo("ICGNetNode: inference triggered...")

        try:
            # Step 1 — convert ROS PointCloud2 to numpy XYZ
            coords, colors = self.pointcloud_to_numpy(self.latest_cloud)            # PointCloud2, color_img -> numpy Nx3 (XYZ) camera_depth_optical_frame
            if coords is None or len(coords) == 0:
                return TriggerResponse(success=False, message="Empty point cloud")
            rospy.loginfo(f"ICGNetNode: raw cloud: {len(coords)} points")

            # Step 2 — transform from camera frame to world frame
            coords_world = self.transform_to_world(coords, self.latest_cloud.header)  
                # transform camera_depth_optical_frame to world frame (ICGNet was trained on point cloud in world frame)
            if coords_world is None:
                return TriggerResponse(success=False, message="TF transform failed")

            # Step 3 — crop to workspace bounds
            coords, colors = self.crop_workspace(coords_world, colors)                          # remove points outside of workspace box
            rospy.loginfo(f"ICGNetNode: after crop: {len(coords_workspace)} points")

            if len(coords) < 100:                                               # error if too many points were removed
                return TriggerResponse(success=False, message="Too few points after crop")

            # Step 4 — convert to torch tensor
            coords_tensor = torch.from_numpy(coords).float().to(self.device)    # numpy -> PyTorch tensor for inference

            # Step 4.5 - prepare color tensor
            colors_tensor = None
            if USE_COLOR and colors is not None:
                colors_tensor = torch.from_numpy(colors).float().to(self.device)
                rospy.loginfo("ICGNetNode: using color features")
            else:
                rospy.loginfo("ICGNetNode: running depth-only inference")

            # Step 5 — run ICGNet inference
            with torch.no_grad():
                predictions = self.model(coords_tensor, colors=colors_tensor)     # Run ICGNet inference using depth coordinates

            # Step 6 — extracts best grasping pose per object instance
            instance_grasps = self.extract_best_grasp_per_instance(predictions)
 
            if len(instance_grasps) == 0:
                return TriggerResponse(success=False, message="No grasps found")
 
            rospy.loginfo(f"ICGNetNode: found {len(instance_grasps)} objects with grasps")


            # Step 7 — publish grasps 
            self.publish_grasps(instance_grasps)            # publish grasps instances
            return TriggerResponse(success=True, message=f"Found {len(instance_grasps)} grasps")

        except Exception as e:
            rospy.logerr(f"ICGNetNode: inference failed: {e}")
            traceback.print_exc()
            return TriggerResponse(success=False, message=str(e))
    
    # ------------------------------------------------------------------
    # Extract one best grasp per object instance
    # ------------------------------------------------------------------

    def extract_best_grasp_per_instance(self, predictions):
        """
        ICGNet returns scene_grasp_poses — a list indexed by instance.
        Each entry contains multiple grasp candidates for that object.
        We pick the single highest-scoring grasp from each instance.
 
        Returns a list of dicts, sorted by score descending:
        [{'position': np.array, 'quaternion': np.array, 'score': float, 'width': float}]
        """
        instance_grasps = []
 
        for instance_id, instance in enumerate(predictions.scene_grasp_poses):
            if instance is None or len(instance.scores) == 0:
                continue  # skip empty instances
 
            # Find index of highest scoring grasp for this instance
            best_idx = int(np.argmax(instance.scores.cpu().numpy()))
            best_score = float(instance.scores[best_idx].cpu().numpy())
 
            # Convert contact point + normal + angle → gripper pose
            orientation_q, position = convert_contact_to_grasp(
                normal    = instance.approach_dirs[best_idx].cpu().numpy(), # not sure if it's correct naming; .approach_dirs etc. - check icgnet output
                contact_pt= instance.contact_pts[best_idx].cpu().numpy(),
                angle_id  = instance.rot_ids[best_idx].cpu().numpy()
                    if hasattr(instance, 'rot_ids') else 0,
                width_pred= float(instance.widths[best_idx].cpu().numpy())
            )
            best_width = float(instance.widths[best_idx].cpu().numpy())
 
            instance_grasps.append({
                'instance_id': instance_id,
                'position':    position,       # np.array [x, y, z]
                'quaternion':  orientation_q,  # np.array [x, y, z, w]
                'score':       best_score,
                'width':       best_width,
            })
 
        # Sort by score descending — highest scoring object first
        instance_grasps.sort(key=lambda g: g['score'], reverse=True)
        return instance_grasps

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def pointcloud_to_numpy(self, cloud_msg):
        """Convert ROS PointCloud2 to numpy Nx3 array."""
        points = list(pc2.read_points(
            cloud_msg, field_names=("x", "y", "z"), skip_nans=True  # reads pointcloud and skips NaN values, iteratively 
        ))
        return np.array(points, dtype=np.float32) if points else None

    def transform_to_world(self, coords, header):
        """Transform Nx3 coords from camera frame to world frame."""
        try:
            tf = self.tf_buffer.lookup_transform(
                'world', header.frame_id, rospy.Time(0), rospy.Duration(1.0)     
            )
        except Exception as e:
            rospy.logerr(f"ICGNetNode: TF failed: {e}")
            return None

        # Standard frame to world transform 
        # T = [[R, t]; [0, 1]]
        # p_world = T x p_camera_homogen
        t = tf.transform.translation
        r = tf.transform.rotation
        T = tf_trans.quaternion_matrix([r.x, r.y, r.z, r.w])
        T[:3, 3] = [t.x, t.y, t.z]

        ones = np.ones((len(coords), 1), dtype=np.float32)
        coords_h = np.hstack([coords, ones])
        return (T @ coords_h.T).T[:, :3].astype(np.float32)

    def crop_workspace(self, coords):
        """Remove points outside robot workspace."""
        mask = (
            (coords[:, 0] > WORKSPACE['x_min']) & (coords[:, 0] < WORKSPACE['x_max']) &
            (coords[:, 1] > WORKSPACE['y_min']) & (coords[:, 1] < WORKSPACE['y_max']) &
            (coords[:, 2] > WORKSPACE['z_min']) & (coords[:, 2] < WORKSPACE['z_max'])
        )
        return coords[mask]

    def publish_grasps(self, orientations, positions, scores):  
        """Publish grasp poses as PoseArray, best grasp first."""
        pose_array = PoseArray()
        pose_array.header.stamp    = rospy.Time.now()
        pose_array.header.frame_id = 'world'

        for i in np.argsort(scores)[::-1]:  # best score first
            pose = Pose()
            pose.position.x    = float(positions[i][0])
            pose.position.y    = float(positions[i][1])
            pose.position.z    = float(positions[i][2])
            pose.orientation.x = float(orientations[i][0])
            pose.orientation.y = float(orientations[i][1])
            pose.orientation.z = float(orientations[i][2])
            pose.orientation.w = float(orientations[i][3])
            pose_array.poses.append(pose)

        self.grasp_pub.publish(pose_array)
        rospy.loginfo(f"ICGNetNode: published {len(pose_array.poses)} poses")
    
    def publish_workspace_marker(self):
        marker = Marker()
        marker.header.frame_id = 'world'
        marker.header.stamp = rospy.Time.now()
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        # Center of the workspace box
        marker.pose.position.x = (WORKSPACE['x_min'] + WORKSPACE['x_max']) / 2
        marker.pose.position.y = (WORKSPACE['y_min'] + WORKSPACE['y_max']) / 2
        marker.pose.position.z = (WORKSPACE['z_min'] + WORKSPACE['z_max']) / 2
        marker.pose.orientation.w = 1.0
        # Size of the box
        marker.scale.x = WORKSPACE['x_max'] - WORKSPACE['x_min']
        marker.scale.y = WORKSPACE['y_max'] - WORKSPACE['y_min']
        marker.scale.z = WORKSPACE['z_max'] - WORKSPACE['z_min']
        # Transparent green
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.2  # very transparent
        self.workspace_pub.publish(marker)
    

if __name__ == '__main__':
    ICGNetNode()

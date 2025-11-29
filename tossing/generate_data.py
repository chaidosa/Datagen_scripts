"""Generate aimed throws with a Franka Panda in PyBullet.

Physics-based throw implementation inspired by TossingBot:
- Computes ballistic release velocity to land at bin
- Moves arm to a throw pose, then applies computed velocity to ball
- Records point clouds and saves episodes with release telemetry
"""

import argparse
from pathlib import Path
import pickle
import time

import h5py
import numpy as np
import pybullet as p
import pybullet_data


def find_link_index(robot_id, link_name):
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        if info[12].decode('utf-8') == link_name:
            return i
    raise RuntimeError(f"Could not find link '{link_name}'")


def compute_throw_velocity(release_pos, landing_pos, release_angle_deg=45.0, g=9.81):
    """
    Compute the release velocity (vx, vy, vz) needed to throw an object
    from release_pos to landing_pos using projectile motion.
    
    This computes the "ideal" velocity for a reference mass=1.0 ball with no drag.
    Different physical properties will cause the actual trajectory to differ.
    
    Args:
        release_pos: (x, y, z) release position
        landing_pos: (x, y, z) target landing position
        release_angle_deg: launch angle above horizontal (degrees)
        g: gravity (positive value)
    
    Returns:
        velocity: np.array([vx, vy, vz]) release velocity vector
    """
    release_pos = np.array(release_pos)
    landing_pos = np.array(landing_pos)
    
    # Horizontal displacement
    dx = landing_pos[0] - release_pos[0]
    dy = landing_pos[1] - release_pos[1]
    delta_h = np.sqrt(dx**2 + dy**2)  # horizontal distance
    delta_z = landing_pos[2] - release_pos[2]  # vertical displacement
    
    # Direction in horizontal plane
    theta = np.arctan2(dy, dx)  # horizontal angle
    phi = np.radians(release_angle_deg)  # vertical launch angle
    
    # Use projectile motion formula:
    # delta_z = delta_h * tan(phi) - g * delta_h^2 / (2 * v^2 * cos^2(phi))
    # Solving for v:
    # v^2 = g * delta_h^2 / (2 * cos^2(phi) * (delta_h * tan(phi) - delta_z))
    
    denominator = delta_h * np.tan(phi) - delta_z
    if denominator <= 0:
        # Target is too high or angle is too shallow — use a steeper angle
        phi = np.radians(60.0)
        denominator = delta_h * np.tan(phi) - delta_z
        if denominator <= 0:
            # Still impossible — just throw hard in the direction
            v_magnitude = 5.0
        else:
            numerator = g * delta_h**2
            v_magnitude = np.sqrt(numerator / (2 * np.cos(phi)**2 * denominator))
    else:
        numerator = g * delta_h**2
        v_magnitude = np.sqrt(numerator / (2 * np.cos(phi)**2 * denominator))
    
    # Clamp velocity to reasonable range
    v_magnitude = np.clip(v_magnitude, 1.0, 10.0)
    
    # Compute velocity components
    v_x = v_magnitude * np.cos(phi) * np.cos(theta)
    v_y = v_magnitude * np.cos(phi) * np.sin(theta)
    v_z = v_magnitude * np.sin(phi)
    
    return np.array([v_x, v_y, v_z], dtype=np.float32)


def depth_to_pointcloud_pybullet(depth_buffer, rgb, view_matrix, proj_matrix, width, height, near, far, max_depth=10.0):
    rgb_flat = rgb[:, :, :3].reshape(-1, 3) / 255.0
    depth_flat = depth_buffer.reshape(-1)
    z_linear = far * near / (far - (far - near) * depth_flat)
    valid = (depth_flat < 1.0) & (z_linear < max_depth) & (z_linear > near)
    rgb_valid = rgb_flat[valid]
    depth_valid = depth_flat[valid]
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    u_flat = u.reshape(-1)
    v_flat = v.reshape(-1)
    x_ndc = (2.0 * u_flat[valid]) / (width - 1.0) - 1.0
    y_ndc = 1.0 - (2.0 * v_flat[valid]) / (height - 1.0)
    z_ndc = 2.0 * depth_valid - 1.0
    points_ndc = np.stack([x_ndc, y_ndc, z_ndc, np.ones_like(z_ndc)], axis=-1)
    view_m = np.array(view_matrix).reshape(4, 4, order='C').T
    proj_m = np.array(proj_matrix).reshape(4, 4, order='C').T
    view_proj_inv = np.linalg.inv(proj_m @ view_m)
    points_world = (view_proj_inv @ points_ndc.T).T
    points_world = points_world[:, :3] / points_world[:, 3, None]
    return points_world.astype(np.float32), rgb_valid.astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_actions", type=int, default=5)
    parser.add_argument("--num_styles_per_action", type=int, default=5)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--num_steps", type=int, default=200)
    parser.add_argument("--capture_every", type=int, default=5)
    parser.add_argument("--out_dir", type=str, default="./robot_aimed_throw_dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    total_episodes = args.num_actions * args.num_styles_per_action
    print(f"[INFO] Will generate {total_episodes} episodes -> {args.out_dir}")

    # Connect
    if args.headless:
        p.connect(p.DIRECT)
    else:
        p.connect(p.GUI)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    sim_dt = 0.01
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(sim_dt)

    # Scene
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=1)
    hand_link_index = find_link_index(robot_id, "panda_hand")

    num_joints = p.getNumJoints(robot_id)
    robot_joint_indices = [i for i in range(num_joints) if p.getJointInfo(robot_id, i)[2] != p.JOINT_FIXED]
    if len(robot_joint_indices) < 7:
        raise RuntimeError("Unexpected robot joint count: found fewer than 7 movable joints")
    arm_joint_indices = robot_joint_indices[:7]

    # Bin (hollow box with open top so ball can land inside)
    bin_pos = [1.6, 0.0, 0.0]  # base at ground level
    bin_half_length = 0.12  # inner half-size in x
    bin_half_width = 0.12  # inner half-size in y
    bin_height = 0.2        # wall height
    wall_thickness = 0.02   # wall thickness
    bin_color = [0.0, 0.5, 1.0, 1.0]
    
    # Floor of the bin
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=[bin_half_length, bin_half_width, wall_thickness / 2]),
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=[bin_half_length, bin_half_width, wall_thickness / 2], rgbaColor=bin_color),
        basePosition=[bin_pos[0], bin_pos[1], wall_thickness / 2]
    )
    
    # Front wall (positive X)
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_thickness / 2, bin_half_width, bin_height / 2]),
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_thickness / 2, bin_half_width, bin_height / 2], rgbaColor=bin_color),
        basePosition=[bin_pos[0] + bin_half_length + wall_thickness / 2, bin_pos[1], bin_height / 2 + wall_thickness]
    )
    
    # Back wall (negative X)
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_thickness / 2, bin_half_width, bin_height / 2]),
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_thickness / 2, bin_half_width, bin_height / 2], rgbaColor=bin_color),
        basePosition=[bin_pos[0] - bin_half_length - wall_thickness / 2, bin_pos[1], bin_height / 2 + wall_thickness]
    )
    
    # Left wall (positive Y)
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=[bin_half_length + wall_thickness, wall_thickness / 2, bin_height / 2]),
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=[bin_half_length + wall_thickness, wall_thickness / 2, bin_height / 2], rgbaColor=bin_color),
        basePosition=[bin_pos[0], bin_pos[1] + bin_half_width + wall_thickness / 2, bin_height / 2 + wall_thickness]
    )
    
    # Right wall (negative Y)
    p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=[bin_half_length + wall_thickness, wall_thickness / 2, bin_height / 2]),
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=[bin_half_length + wall_thickness, wall_thickness / 2, bin_height / 2], rgbaColor=bin_color),
        basePosition=[bin_pos[0], bin_pos[1] - bin_half_width - wall_thickness / 2, bin_height / 2 + wall_thickness]
    )

    ball_radius = 0.05
    ball_col = p.createCollisionShape(p.GEOM_SPHERE, radius=ball_radius)
    ball_viz = p.createVisualShape(p.GEOM_SPHERE, radius=ball_radius, rgbaColor=[1.0, 0.0, 0.0, 1.0])
    ball_id = p.createMultiBody(baseMass=1.0, baseCollisionShapeIndex=ball_col, baseVisualShapeIndex=ball_viz, basePosition=[0, 0, -10])

    # Camera
    width, height = 640, 480
    near, far = 0.1, 20.0
    fov_y_deg = 50.0
    aspect = width / height
    cam_eye = [2.0, -2.5, 1.5]
    cam_target = [1.5, 0.0, 0.5]
    view_matrix = p.computeViewMatrix(cam_eye, cam_target, [0, 0, 1])
    proj_matrix = p.computeProjectionMatrixFOV(fov_y_deg, aspect, near, far)
    if not args.headless:
        p.resetDebugVisualizerCamera(cameraDistance=3.0, cameraYaw=60, cameraPitch=-25, cameraTargetPosition=cam_target)

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Robot poses (9 elements: 7 arm + 2 fingers)
    home_joints = [0.0, -0.785, 0.0, -2.356, 0.0, 1.57, 0.785, 0.04, 0.04]
    # Throw pose: arm extended forward and slightly up, ready to release
    throw_joints = [0.0, 0.3, 0.0, -1.0, 0.0, 1.3, 0.785, 0.04, 0.04]

    episode_counter = 0
    rng = np.random.RandomState(0)

    # Perception noise parameters (simulates sensor/vision uncertainty)
    position_noise_std = 0.02  # 2cm standard deviation in position estimate

    for i_action in range(args.num_actions):
        # TRUE landing target (ground truth position in bin)
        true_target_x = bin_pos[0] + rng.uniform(-bin_half_length * 0.8, bin_half_length * 0.8)
        true_target_y = bin_pos[1] + rng.uniform(-bin_half_width * 0.8, bin_half_width * 0.8)
        true_target_z = wall_thickness + 0.05  # just above bin floor
        true_landing_pos = np.array([true_target_x, true_target_y, true_target_z])
        
        # NOISY/PERCEIVED landing target (what the robot "thinks" the target is)
        # This simulates perception errors from vision/sensors
        noise = rng.normal(0, position_noise_std, size=3)
        noise[2] = 0  # Keep z noise minimal (height is usually more accurate)
        perceived_landing_pos = true_landing_pos + noise
        
        # Compute throw velocity based on NOISY/PERCEIVED target
        # This is what a real robot would do - plan based on its perception
        # We need to get the release position first (from throw pose)
        # Reset robot to home, then move to throw pose to get release position
        for j, pos in zip(robot_joint_indices, home_joints):
            p.resetJointState(robot_id, j, pos)
        for _ in range(80):
            p.setJointMotorControlArray(robot_id, arm_joint_indices, p.POSITION_CONTROL,
                                        targetPositions=throw_joints[:7], forces=[200] * 7)
            p.stepSimulation()
        link_state = p.getLinkState(robot_id, hand_link_index, computeLinkVelocity=1)
        release_pos = np.array(link_state[0])
        action_velocity = compute_throw_velocity(release_pos, perceived_landing_pos, release_angle_deg=45.0)
        
        print(f"Action {i_action+1}/{args.num_actions}:")
        print(f"    True target:     {np.round(true_landing_pos, 3)}")
        print(f"    Perceived target:{np.round(perceived_landing_pos, 3)} (noise: {np.round(noise[:2], 3)})")
        print(f"    Velocity: {np.linalg.norm(action_velocity):.2f} m/s")

        for j_style in range(args.num_styles_per_action):
            # Sample different physical properties for each style
            restitution = rng.uniform(0.1, 0.9)
            mass = rng.uniform(0.5, 20.0)
            friction = rng.uniform(0.1, 0.8)
            style_z = np.array([restitution, mass, friction], dtype=np.float32)
            
            print(f"  Style {j_style+1}/{args.num_styles_per_action}: m={mass:.2f}, f={friction:.2f}, r={restitution:.2f}")

            p.changeDynamics(ball_id, -1, mass=mass, lateralFriction=friction, restitution=restitution)

            # Reset scene
            p.resetBasePositionAndOrientation(ball_id, [0, 0, -10], [0, 0, 0, 1])
            for j, pos in zip(robot_joint_indices, home_joints):
                p.resetJointState(robot_id, j, pos)

            # Attach ball to hand
            hand_state = p.getLinkState(robot_id, hand_link_index)
            p.resetBasePositionAndOrientation(ball_id, hand_state[0], hand_state[1])
            constraint_id = p.createConstraint(parentBodyUniqueId=robot_id, parentLinkIndex=hand_link_index,
                                               childBodyUniqueId=ball_id, childLinkIndex=-1,
                                               jointType=p.JOINT_FIXED, jointAxis=[0, 0, 0],
                                               parentFramePosition=[0, 0, 0], childFramePosition=[0, 0, 0])
            p.changeConstraint(constraint_id, maxForce=1e5)

            # Move arm to throw pose (with ball attached)
            for _ in range(80):
                p.setJointMotorControlArray(robot_id, arm_joint_indices, p.POSITION_CONTROL,
                                            targetPositions=throw_joints[:7], forces=[200] * 7)
                p.stepSimulation()
                if not args.headless:
                    time.sleep(sim_dt)

            # Get release position and apply the pre-computed action velocity
            # Same velocity for all styles within this action
            link_state = p.getLinkState(robot_id, hand_link_index, computeLinkVelocity=1)
            release_pos = np.array(link_state[0])
            throw_velocity = action_velocity  # use the velocity computed once per action

            # Release ball and apply computed velocity
            p.removeConstraint(constraint_id)
            p.resetBaseVelocity(ball_id, linearVelocity=throw_velocity.tolist(), angularVelocity=[0, 0, 0])

            # Log release info
            vel_ball, _ = p.getBaseVelocity(ball_id)
            ball_speed = np.linalg.norm(vel_ball)
            release_info = {
                'step': 0,
                'hand_velocity': throw_velocity,
                'hand_speed': float(ball_speed),
                'ball_speed': float(ball_speed),
                'hand_pos': release_pos.astype(np.float32),
                'true_landing_target': true_landing_pos.astype(np.float32),
                'perceived_landing_target': perceived_landing_pos.astype(np.float32),
                'perception_noise': noise.astype(np.float32),
            }
            print(f"    Released with v={ball_speed:.2f} m/s toward perceived {np.round(perceived_landing_pos, 2)}")

            # Record ball flight trajectory
            # Apply air drag during flight: F_drag = -drag_coeff * v * |v|
            # Key physics: a = F/m, so lighter balls decelerate MORE from same drag force
            # This causes:
            #   - Heavy balls: less affected by drag → may overshoot (more momentum)
            #   - Light balls: more affected by drag → may undershoot (lose speed quickly)
            # Base drag coefficient (can tune this)
            base_drag = 0.1 + friction * 0.2  # rougher surface = more drag (0.1 to 0.26)
            
            # Record pose (translation + rotation) per timestep
            ball_translations = []  # (T, 3) - position xyz
            ball_rotations = []     # (T, 4) - quaternion xyzw
            ball_velocities = []    # (T, 3) - linear velocity
            hand_translations = []  # (T, 3) - robot hand position
            hand_rotations = []     # (T, 4) - robot hand orientation
            
            # Point clouds only for first frame (per object)
            first_frame_pointclouds = {}  # {'ball': (points, colors), 'hand': ..., 'bin': ...}
            first_frame_captured = False
            
            for step in range(args.num_steps):
                # Apply quadratic drag: F = -c * v * |v| (more realistic)
                vel_ball, ang_vel_ball = p.getBaseVelocity(ball_id)
                vel_ball = np.array(vel_ball)
                speed = np.linalg.norm(vel_ball)
                if speed > 0.01:
                    # Drag force proportional to v^2, opposing velocity direction
                    drag_force = -base_drag * speed * vel_ball
                    # PyBullet applies F, and a = F/m internally
                    # So lighter balls (small m) get higher acceleration from same force
                    p.applyExternalForce(ball_id, -1, drag_force.tolist(), [0, 0, 0], p.WORLD_FRAME)
                
                p.stepSimulation()
                # Keep arm in throw pose during recording
                p.setJointMotorControlArray(robot_id, arm_joint_indices, p.POSITION_CONTROL,
                                            targetPositions=throw_joints[:7], forces=[200] * 7)
                
                # Record poses at every capture step
                if step % args.capture_every == 0:
                    # Ball pose
                    ball_pos, ball_orn = p.getBasePositionAndOrientation(ball_id)
                    ball_vel, _ = p.getBaseVelocity(ball_id)
                    ball_translations.append(np.array(ball_pos, dtype=np.float32))
                    ball_rotations.append(np.array(ball_orn, dtype=np.float32))  # quaternion (x,y,z,w)
                    ball_velocities.append(np.array(ball_vel, dtype=np.float32))
                    
                    # Robot hand pose
                    hand_state = p.getLinkState(robot_id, hand_link_index)
                    hand_translations.append(np.array(hand_state[0], dtype=np.float32))
                    hand_rotations.append(np.array(hand_state[1], dtype=np.float32))
                    
                    # Capture point cloud ONLY for first frame
                    if not first_frame_captured:
                        w, h, rgb, depth_buffer, seg = p.getCameraImage(
                            width=width, height=height, 
                            viewMatrix=view_matrix, projectionMatrix=proj_matrix, 
                            renderer=p.ER_BULLET_HARDWARE_OPENGL
                        )
                        full_points, full_colors = depth_to_pointcloud_pybullet(
                            depth_buffer, rgb, view_matrix, proj_matrix, 
                            width, height, near, far
                        )
                        
                        # Store first frame point cloud and initial poses for each object
                        # Ball: generate canonical sphere point cloud centered at origin
                        # (or use segmentation to extract ball points)
                        first_frame_pointclouds['scene'] = {
                            'points': full_points.astype(np.float32),
                            'colors': full_colors.astype(np.float32),
                        }
                        
                        # Store initial poses (frame 0) for reference
                        first_frame_pointclouds['ball'] = {
                            'translation': np.array(ball_pos, dtype=np.float32),
                            'rotation': np.array(ball_orn, dtype=np.float32),
                            'radius': ball_radius,
                        }
                        first_frame_pointclouds['hand'] = {
                            'translation': np.array(hand_state[0], dtype=np.float32),
                            'rotation': np.array(hand_state[1], dtype=np.float32),
                        }
                        first_frame_pointclouds['bin'] = {
                            'translation': np.array(bin_pos, dtype=np.float32),
                            'rotation': np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                            'half_extents': np.array([bin_half_length, bin_half_width, bin_height], dtype=np.float32),
                        }
                        
                        first_frame_captured = True
                        
                if not args.headless:
                    time.sleep(sim_dt)
            
            # Save episode as scene folder with one HDF5 file per frame
            # Structure: scene_XXXX/1.h5, 2.h5, ..., N.h5 + metadata.h5
            scene_dir = output_dir / f"scene_{episode_counter:04d}"
            scene_dir.mkdir(parents=True, exist_ok=True)
            
            # Save metadata file (action, style, release info, bin pose)
            action_a = throw_velocity
            with h5py.File(scene_dir / "metadata.h5", 'w') as f:
                f.create_dataset('action', data=action_a)
                f.create_dataset('style', data=style_z)
                f.create_dataset('num_frames', data=len(ball_translations))
                
                # Bin pose (static)
                bin_grp = f.create_group('bin')
                bin_grp.create_dataset('translation', data=np.array(bin_pos, dtype=np.float32))
                bin_grp.create_dataset('rotation', data=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
                bin_grp.create_dataset('half_extents', data=np.array([bin_half_length, bin_half_width, bin_height], dtype=np.float32))
                
                # Release telemetry
                if release_info is not None:
                    rel_grp = f.create_group('release')
                    rel_grp.create_dataset('step', data=release_info['step'])
                    rel_grp.create_dataset('hand_velocity', data=release_info['hand_velocity'])
                    rel_grp.create_dataset('hand_speed', data=release_info['hand_speed'])
                    rel_grp.create_dataset('ball_speed', data=release_info['ball_speed'])
                    rel_grp.create_dataset('hand_pos', data=release_info['hand_pos'])
                    rel_grp.create_dataset('true_landing_target', data=release_info['true_landing_target'])
                    rel_grp.create_dataset('perceived_landing_target', data=release_info['perceived_landing_target'])
                    rel_grp.create_dataset('perception_noise', data=release_info['perception_noise'])
            
            # Save each frame as a separate HDF5 file (1.h5, 2.h5, ...)
            num_frames = len(ball_translations)
            
            # Convert lists to numpy arrays
            ball_translations_arr = np.stack(ball_translations, axis=0)  # (T, 3)
            ball_rotations_arr = np.stack(ball_rotations, axis=0)        # (T, 4)
            ball_velocities_arr = np.stack(ball_velocities, axis=0)      # (T, 3)
            hand_translations_arr = np.stack(hand_translations, axis=0)  # (T, 3)
            hand_rotations_arr = np.stack(hand_rotations, axis=0)        # (T, 4)
            
            for t in range(num_frames):
                frame_file = scene_dir / f"{t+1}.h5"  # 1-indexed: 1.h5, 2.h5, ...
                with h5py.File(frame_file, 'w') as f:
                    # Ball pose
                    ball_grp = f.create_group('ball')
                    ball_grp.create_dataset('translation', data=ball_translations_arr[t])  # (3,)
                    ball_grp.create_dataset('rotation', data=ball_rotations_arr[t])        # (4,)
                    ball_grp.create_dataset('velocity', data=ball_velocities_arr[t])       # (3,)
                    
                    # Hand pose
                    hand_grp = f.create_group('hand')
                    hand_grp.create_dataset('translation', data=hand_translations_arr[t])  # (3,)
                    hand_grp.create_dataset('rotation', data=hand_rotations_arr[t])        # (4,)
                    
                    # Point cloud only for first frame (t=0)
                    if t == 0:
                        pc_grp = f.create_group('pointcloud')
                        pc_grp.create_dataset('points', data=first_frame_pointclouds['scene']['points'], compression='gzip')
                        pc_grp.create_dataset('colors', data=first_frame_pointclouds['scene']['colors'], compression='gzip')
            
            # Save phases_dict.pkl with point cloud data, object properties, and action
            phases_dict = {
                # Action (throw velocity)
                'action': action_a.astype(np.float32),
                
                # Object properties (ball physical properties)
                'object_properties': {
                    'mass': float(mass),
                    'friction': float(friction),
                    'restitution': float(restitution),
                    'radius': float(ball_radius),
                },
                
                # Style vector [restitution, mass, friction]
                'style': style_z,
                
                # First frame point cloud (scene) - apply transforms to get other frames
                'first_frame': {
                    'pointcloud': first_frame_pointclouds['scene']['points'],
                    'pointcloud_colors': first_frame_pointclouds['scene']['colors'],
                    # Initial poses at frame 0 (reference for transforms)
                    'ball_pose': first_frame_pointclouds['ball'],
                    'hand_pose': first_frame_pointclouds['hand'],
                    'bin_pose': first_frame_pointclouds['bin'],
                },
                
                # Object poses per frame (numpy arrays) - use these to transform first frame
                'ball_translations': ball_translations_arr,  # (T, 3)
                'ball_rotations': ball_rotations_arr,        # (T, 4) quaternion xyzw
                'ball_velocities': ball_velocities_arr,      # (T, 3)
                'hand_translations': hand_translations_arr,  # (T, 3)
                'hand_rotations': hand_rotations_arr,        # (T, 4)
                
                # Bin info (static - doesn't move)
                'bin': {
                    'translation': np.array(bin_pos, dtype=np.float32),
                    'rotation': np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                    'half_extents': np.array([bin_half_length, bin_half_width, bin_height], dtype=np.float32),
                },
                
                # Release info
                'release': {
                    'hand_velocity': release_info['hand_velocity'],
                    'hand_speed': release_info['hand_speed'],
                    'ball_speed': release_info['ball_speed'],
                    'hand_pos': release_info['hand_pos'],
                    'true_landing_target': release_info['true_landing_target'],
                    'perceived_landing_target': release_info['perceived_landing_target'],
                    'perception_noise': release_info['perception_noise'],
                },
                
                # Metadata
                'num_frames': num_frames,
            }
            
            with open(scene_dir / "phases_dict.pkl", 'wb') as f:
                pickle.dump(phases_dict, f)

            print(f"    Saved: {scene_dir.name}/ ({num_frames} frames + phases_dict.pkl)")
            episode_counter += 1

    p.disconnect()
    print(f"Done. Generated {episode_counter} scenes in {output_dir.resolve()}")


if __name__ == '__main__':
    main()
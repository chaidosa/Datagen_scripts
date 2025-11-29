#!/usr/bin/env python3
"""
PyBullet simulation of cube stacking with Kubric-style data export.

This script runs scenarios of dropping a cube onto a pre-built stack.
For each episode, it saves:
1.  A 'phases_dict.pkl' with static point cloud and mesh data for the cubes.
2.  A series of '<frame>.h5' files with the per-frame position and rotation
    of every cube in the scene.
3.  An 'actions.pkl' file containing the drop_offset and drop_height for
    that episode.
"""

import numpy as np
import pybullet as p
import pybullet_data
import time
import random
import os
import pickle
import h5py
import logging
import trimesh  # We need this for mesh processing
import argparse # <--- NEW
from typing import Dict, List, Tuple, Any

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO)

# --- Constants for Data Generation (from your Kubric script) ---
POINT_CLOUD_SIZE = 2048
POINT_SPACING = 0.05
BOX_HALF_EXTENTS = [0.05, 0.05, 0.05]
BOX_HEIGHT = BOX_HALF_EXTENTS[2] * 2

# --- Stack Configuration Parameters ---
MIN_STACK_HEIGHT = 1
MAX_STACK_HEIGHT = 4
PLACEMENT_JITTER = 0.03  # 3cm max jitter
ROTATION_JITTER = 0.2    # radians max rotation

# =============================================================================
# HELPER FUNCTIONS (Borrowed from your Kubric Script)
# =============================================================================

def store_data(names: List[str], data: List[Any], filename: str) -> None:
    """Store data in HDF5 format."""
    with h5py.File(filename, 'w') as f:
        for i, name in enumerate(names):
            f.create_dataset(name, data=data[i])

def voxelize(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxelize point cloud to ensure even distribution."""
    points_vox = np.floor(points / voxel_size)
    _, indices = np.unique(points_vox, return_index=True, axis=0)
    return indices

def sample_points_on_mesh(vertices: np.ndarray, faces: np.ndarray, n_points: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample points on a mesh surface with area-weighted sampling."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    samples, face_indices = trimesh.sample.sample_surface(mesh, n_points)
    normals = mesh.face_normals[face_indices]
    return samples, normals, face_indices

def mesh_to_point_cloud(mesh: trimesh.Trimesh, num_points: int, spacing: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert trimesh object to point cloud.
    Returns points, normals, face_indices, vertices, and faces.
    """
    vertices = np.array(mesh.vertices)
    faces = np.array(mesh.faces)
    
    # Oversample to ensure we have enough after voxelization
    samples, normals, face_indices = sample_points_on_mesh(vertices, faces, int(10 * num_points))
    
    # Voxelize
    idx = voxelize(samples, voxel_size=spacing)
    samples = samples[idx]
    normals = normals[idx]
    face_indices = face_indices[idx]
    
    # If still not enough points, resample without voxelization (rare)
    if samples.shape[0] < num_points:
        logging.warning("Voxelization resulted in too few points. Resampling directly.")
        samples, normals, face_indices = sample_points_on_mesh(vertices, faces, num_points)
        
    # Truncate to desired number
    if samples.shape[0] > num_points:
        indices = np.random.choice(samples.shape[0], num_points, replace=False)
        samples = samples[indices]
        normals = normals[indices]
        face_indices = face_indices[indices]
        
    return samples, normals, face_indices, vertices, faces

# =============================================================================
# PYBULLET SIMULATION FUNCTIONS (Modified for Data Logging)
# =============================================================================

def create_random_box(position, orientation):
    """
    Creates a single box with randomized physical properties.
    NOTE: This function no longer prints to console to reduce spam.
    """
    mass = random.uniform(0.1, 2.0)
    lateral_friction = random.uniform(0.2, 1.0)
    restitution = random.uniform(0.0, 0.7)
    
    box_visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=BOX_HALF_EXTENTS,
        rgbaColor=[random.random(), random.random(), random.random(), 1]
    )
    box_collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=BOX_HALF_EXTENTS
    )
    box_body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=box_collision_shape_id,
        baseVisualShapeIndex=box_visual_shape_id,
        basePosition=position,
        baseOrientation=orientation
    )
    p.changeDynamics(
        box_body_id, -1,
        lateralFriction=lateral_friction,
        restitution=restitution
    )
    return box_body_id

def generate_random_stack_configuration(stack_center=[0.0, 0.0]):
    """Generate a random stack configuration with varying height and placement."""
    stack_height = random.randint(MIN_STACK_HEIGHT, MAX_STACK_HEIGHT)
    configuration = []
    
    for i in range(stack_height):
        z = BOX_HEIGHT / 2 + i * BOX_HEIGHT
        
        # Add random jitter to position (except first box which stays centered)
        if i == 0:
            jitter_x, jitter_y = 0.0, 0.0
        else:
            jitter_x = random.uniform(-PLACEMENT_JITTER, PLACEMENT_JITTER)
            jitter_y = random.uniform(-PLACEMENT_JITTER, PLACEMENT_JITTER)
            
        pos = [stack_center[0] + jitter_x, stack_center[1] + jitter_y, z]
        
        # Add random rotation around Z-axis
        rotation_z = random.uniform(-ROTATION_JITTER, ROTATION_JITTER)
        orientation = p.getQuaternionFromEuler([0, 0, rotation_z])
        
        configuration.append((np.array(pos), orientation))
    
    return configuration

def generate_drop_height():
    """Generate drop height: 50% between 0.15-0.2m, 50% between 0.2-0.5m."""
    if random.random() < 0.5:
        return random.uniform(0.15, 0.2)
    else:
        return random.uniform(0.2, 0.5)

def check_stack_stability(box_ids, stack_pos, tolerance=0.075): 
    """Check if the stack is still stable."""
    for i, box_id in enumerate(box_ids):
        pos, orn = p.getBasePositionAndOrientation(box_id)
        horizontal_dist = np.sqrt((pos[0] - stack_pos[0])**2 + (pos[1] - stack_pos[1])**2)
        expected_z_base = BOX_HEIGHT / 2 + i * BOX_HEIGHT
        z_deviation = abs(pos[2] - expected_z_base)
        euler = p.getEulerFromQuaternion(orn)
        tilt_angle = max(abs(euler[0]), abs(euler[1]))
        
        if horizontal_dist > tolerance or z_deviation > (BOX_HEIGHT * 0.75) or tilt_angle > 0.5:
            logging.info(f"    ⚠ Stack stability check: FAILED! Box {i} deviated.")
            return False
    logging.info("    ✓ Stack stability check: PASSED")
    return True

# --- MODIFIED SIMULATION FUNCTION ---
def run_drop_stacking_simulation(
    output_dir: str,
    stack_configuration: List[Tuple[np.ndarray, Any]], 
    drop_offset: List[float], 
    drop_height: float,
    use_gui: bool = True,  # <--- NEW PARAMETER
    sim_dt: float = 0.01,
    observe_duration_steps: int = 1000
    ):
    """
    Runs one simulation using a PRE-DEFINED stack configuration
    and saves all data to the output_dir.
    """
    
    # --- 0. Create Output Directory ---
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. Setup Environment ---
    # <--- MODIFIED: Connect with GUI or DIRECT mode ---
    if use_gui:
        physicsClient = p.connect(p.GUI)
    else:
        physicsClient = p.connect(p.DIRECT)
    # <--- END MODIFICATION ---
        
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(sim_dt)
    p.setRealTimeSimulation(0)
    
    # <--- MODIFIED: Only configure camera in GUI mode ---
    if use_gui:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(1.2, 45, -30, [0, 0, 0.3])
    # <--- END MODIFICATION ---
    
    p.loadURDF("plane.urdf")
    
    # --- 2. Generate Static Data (phases_dict.pkl) ---
    logging.info(f"  Generating static data for {output_dir}...")
    
    # Create a single canonical trimesh box
    canonical_box_mesh = trimesh.primitives.Box(extents=[d * 2 for d in BOX_HALF_EXTENTS])
    
    # Sample point cloud from this mesh
    points, normals, face_idx, verts, faces = mesh_to_point_cloud(
        canonical_box_mesh, POINT_CLOUD_SIZE, POINT_SPACING
    )
    
    num_saved_frames = observe_duration_steps // 10
    
    n_objects = len(stack_configuration) + 1  # Stack + 1 dropped cube
    n_particles = n_objects * POINT_CLOUD_SIZE
    
    # Build instance indices
    instance_idx = [i * POINT_CLOUD_SIZE for i in range(n_objects + 1)]
    instance = list(range(n_objects))

    # All objects are the same, so we just replicate the *reference* to the mesh data
    phases_dict = {
        "instance_idx": instance_idx,
        "instance": instance,
        "time_step": num_saved_frames, 
        "n_objects": n_objects,
        "n_particles": n_particles,
        "obj_points": [points], # Only store the *one* unique point cloud
        "obj_normals": [normals],
        "face_idx": [face_idx],
        "verts": [verts],
        "faces": [faces],
        "dt": sim_dt * 10 
    }
    
    with open(os.path.join(output_dir, 'phases_dict.pkl'), "wb") as pf:
        pickle.dump(phases_dict, pf)

    # --- 3. Save Action Data ---
    actions_dict = {
        "drop_offset": drop_offset,
        "drop_height": drop_height
    }
    with open(os.path.join(output_dir, 'actions.pkl'), "wb") as pf:
        pickle.dump(actions_dict, pf)

    # --- 4. Create Initial Stack from Configuration ---
    logging.info(f"  Building initial stack with {len(stack_configuration)} boxes...")
    box_ids = []
    
    for i, (pos, orientation) in enumerate(stack_configuration):
        box_id = create_random_box(pos, orientation)
        box_ids.append(box_id)
        logging.info(f"    Box {i+1}: pos={pos}, height={pos[2]:.3f}m")
        
    # --- 5. Let the Stack Settle (Briefly) ---
    for _ in range(100): # 1 second settle
        p.stepSimulation()
    
    # --- 6. Create and Drop New Box ---
    top_box_pos, _ = p.getBasePositionAndOrientation(box_ids[-1]) 
    drop_pos = [
        top_box_pos[0] + drop_offset[0], 
        top_box_pos[1] + drop_offset[1], 
        top_box_pos[2] + (BOX_HEIGHT / 2) + drop_height 
    ]
    
    # Create dropped box with neutral orientation
    drop_orientation = p.getQuaternionFromEuler([0, 0, 0])
    new_box_id = create_random_box(drop_pos, drop_orientation)
    all_boxes = box_ids + [new_box_id]
    
    # --- 7. Run Simulation and Save Dynamic Data (<frame>.h5) ---
    logging.info(f"  Running simulation for {observe_duration_steps} steps, saving every 10th frame...") 
    
    for step in range(observe_duration_steps):
        p.stepSimulation()
        
        # This check *already* works for both GUI and DIRECT mode
        # No change needed here
        if p.getConnectionInfo()["connectionMethod"] == p.GUI:
             time.sleep(sim_dt)
        
        if step % 10 == 0:
            positions = []
            rotations = []
            
            for box_id in all_boxes:
                pos, orn = p.getBasePositionAndOrientation(box_id)
                rot_kubric_order = np.array([orn[3], orn[0], orn[1], orn[2]])
                positions.append(np.array(pos))
                rotations.append(rot_kubric_order)
            
            positions_np = np.array(positions)
            rotations_np = np.array(rotations)
            
            frame_index = step // 10
            data_names = ['obj_positions', 'obj_rotations']
            data = [positions_np, rotations_np]
            store_data(data_names, data, os.path.join(output_dir, f"{frame_index}.h5"))
    
    # --- 8. Final Status Check & Cleanup ---
    logging.info("  Checking final state...")
    stack_pos = [0.0, 0.0] # Center
    final_stable = check_stack_stability(all_boxes, stack_pos)
    
    if final_stable:
        logging.info("  ✅ EPISODE RESULT: Stable")
    else:
        logging.info("  ❌ EPISODE RESULT: Collapsed")
    
    # This check *already* works for both GUI and DIRECT mode
    # No change needed here
    if p.getConnectionInfo()["connectionMethod"] == p.GUI:
        time.sleep(1) # Pause to see final state in GUI
    
    p.disconnect()
    return final_stable

# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================
if __name__ == "__main__":
    
    # --- NEW: Add Argument Parser ---
    parser = argparse.ArgumentParser(description="Generate PyBullet Stacking Data")
    parser.add_argument('--headless', action='store_true', 
                        help='Run in headless mode (p.DIRECT) for faster data generation.')
    args = parser.parse_args()
    
    use_gui = not args.headless
    # --- END NEW ---
    
    BASE_OUTPUT_DIR = "stacking_data_var"
    NUM_EPISODES = 15000  # Total episodes with different configurations
    
    # Simulation parameters
    SIM_DT = 0.01
    OBSERVE_STEPS = 500 
    
    print("\n" + "="*70)
    print("PyBullet Stacking Experiment with Random Configurations".center(70))
    print("="*70)
    
    # --- NEW: Print GUI status ---
    if use_gui:
        print("Running in GUI mode. (Add --headless for faster generation)")
    else:
        print("Running in HEADLESS mode (p.DIRECT).")
    # --- END NEW ---

    print(f"Base output directory: {BASE_OUTPUT_DIR}")
    print(f"Total Episodes: {NUM_EPISODES} (each with unique configuration)")
    print(f"Stack Height Range: {MIN_STACK_HEIGHT}-{MAX_STACK_HEIGHT} boxes")
    print(f"Drop Height: 50% (0.15-0.2m), 50% (0.2-0.5m)")
    print(f"Observation Steps: {OBSERVE_STEPS} (Saving every 10th step)")
    print(f"Total Saved Frames: {OBSERVE_STEPS // 10}")
    print("="*70 + "\n")

    # --- 1. Run Episodes with Random Configurations ---
    stack_center = [0.0, 0.0]
    total_successes = 0
    height_stats = {i: 0 for i in range(MIN_STACK_HEIGHT, MAX_STACK_HEIGHT + 1)}
    drop_height_stats = {'low': 0, 'high': 0}
    
    logging.info("Starting episodes with random stack configurations...\n")
    
    for e_idx in range(NUM_EPISODES):
        print(f"\n--- Episode {e_idx + 1} / {NUM_EPISODES} ---")
        
        # Generate unique configuration for this episode
        stack_config = generate_random_stack_configuration(stack_center)
        stack_height = len(stack_config)
        height_stats[stack_height] += 1
        
        # Generate variable drop height
        drop_height = generate_drop_height()
        if drop_height < 0.2:
            drop_height_stats['low'] += 1
        else:
            drop_height_stats['high'] += 1
        
        # Define output path for this specific episode
        episode_output_dir = os.path.join(BASE_OUTPUT_DIR, f"episode_{e_idx+1:04d}")
        
        # Drop parameters
        drop_offset = [random.uniform(-0.03, 0.03), random.uniform(-0.03, 0.03)]
        
        print(f"  Stack height: {stack_height} boxes")
        print(f"  Drop height: {drop_height:.3f}m")
        print(f"  Drop offset: [{drop_offset[0]:.3f}, {drop_offset[1]:.3f}]")
        
        # Run simulation
        success = run_drop_stacking_simulation(
            output_dir=episode_output_dir,
            stack_configuration=stack_config,
            drop_offset=drop_offset,
            drop_height=drop_height,
            use_gui=use_gui,
            sim_dt=SIM_DT,
            observe_duration_steps=OBSERVE_STEPS
        )
        
        if success:
            total_successes += 1
        
        # Print progress every 50 episodes
        if (e_idx + 1) % 50 == 0:
            current_rate = 100 * total_successes / (e_idx + 1)
            print(f"\n  Progress: {e_idx + 1}/{NUM_EPISODES} episodes")
            print(f"  Current stability rate: {current_rate:.1f}%")

    
    # --- 2. Final Summary ---
    overall_rate = 100 * total_successes / NUM_EPISODES
    
    print("\n" + "="*70)
    print("OVERALL EXPERIMENT SUMMARY".center(70))
    print("="*70)
    print(f"Total Episodes: {NUM_EPISODES}")
    print(f"Successful (Stable): {total_successes} ({overall_rate:.1f}%)")
    print(f"Failed (Collapsed): {NUM_EPISODES - total_successes} ({100 - overall_rate:.1f}%)")
    print("\nStack Height Distribution:")
    for height in range(MIN_STACK_HEIGHT, MAX_STACK_HEIGHT + 1):
        count = height_stats[height]
        percentage = 100 * count / NUM_EPISODES
        print(f"  {height} boxes: {count} episodes ({percentage:.1f}%)")
    
    print("\nDrop Height Distribution:")
    low_count = drop_height_stats['low']
    high_count = drop_height_stats['high']
    print(f"  Low (0.15-0.2m): {low_count} episodes ({100 * low_count / NUM_EPISODES:.1f}%)")
    print(f"  High (0.2-0.5m): {high_count} episodes ({100 * high_count / NUM_EPISODES:.1f}%)")
        
    print(f"\nData saved to '{BASE_OUTPUT_DIR}'")
    print("="*70)
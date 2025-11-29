"""
Helper functions to apply per-object transformations.

Given the first frame point cloud and per-frame poses, you can reconstruct
the scene at any frame by applying rigid body transforms to each object.
"""

import numpy as np
import pickle
from scipy.spatial.transform import Rotation


def quaternion_to_rotation_matrix(q):
    """Convert quaternion (x, y, z, w) to 3x3 rotation matrix."""
    return Rotation.from_quat(q).as_matrix()


def apply_rigid_transform(points, translation, rotation_quat):
    """
    Apply rigid body transform to points.
    
    Args:
        points: (N, 3) array of 3D points
        translation: (3,) translation vector
        rotation_quat: (4,) quaternion (x, y, z, w)
    
    Returns:
        transformed_points: (N, 3) array
    """
    R = quaternion_to_rotation_matrix(rotation_quat)
    return points @ R.T + translation


def transform_object_points(points, 
                            initial_translation, initial_rotation,
                            target_translation, target_rotation):
    """
    Transform object points from initial pose to target pose.
    
    Steps:
    1. Undo initial transform (move to origin/canonical pose)
    2. Apply target transform
    
    Args:
        points: (N, 3) points in world frame at initial pose
        initial_translation: (3,) initial position
        initial_rotation: (4,) initial quaternion (x,y,z,w)
        target_translation: (3,) target position
        target_rotation: (4,) target quaternion (x,y,z,w)
    
    Returns:
        transformed_points: (N, 3) points at target pose
    """
    # Step 1: Transform points to object's local/canonical frame
    # (undo initial rotation and translation)
    R_init = quaternion_to_rotation_matrix(initial_rotation)
    points_local = (points - initial_translation) @ R_init  # inverse rotation = R.T, but we use R since we're going backwards
    
    # Step 2: Apply target transform
    R_target = quaternion_to_rotation_matrix(target_rotation)
    points_target = points_local @ R_target.T + target_translation
    
    return points_target


def get_ball_points_at_frame(data, frame_idx):
    """
    Get ball point cloud at a specific frame.
    
    Since we don't have per-object segmented point clouds, we generate
    a canonical sphere and transform it to the ball's pose at frame_idx.
    
    Args:
        data: phases_dict loaded from pickle
        frame_idx: frame index (0 to num_frames-1)
    
    Returns:
        ball_points: (N, 3) ball point cloud at frame
    """
    # Generate canonical sphere point cloud (centered at origin)
    radius = data['object_properties']['radius']
    ball_points = generate_sphere_pointcloud(radius, num_points=500)
    
    # Apply transform for target frame
    target_translation = data['ball_translations'][frame_idx]
    target_rotation = data['ball_rotations'][frame_idx]
    
    return apply_rigid_transform(ball_points, target_translation, target_rotation)


def get_hand_points_at_frame(data, frame_idx, hand_canonical_points=None):
    """
    Get robot hand point cloud at a specific frame.
    
    Args:
        data: phases_dict loaded from pickle
        frame_idx: frame index (0 to num_frames-1)
        hand_canonical_points: (N, 3) canonical hand points centered at origin.
                               If None, generates a simple box approximation.
    
    Returns:
        hand_points: (N, 3) hand point cloud at frame
    """
    if hand_canonical_points is None:
        # Generate a simple box approximation for the gripper
        # Franka hand is roughly 8cm x 8cm x 4cm
        hand_canonical_points = generate_box_pointcloud(
            half_extents=[0.04, 0.04, 0.02], 
            num_points=300
        )
    
    # Apply transform for target frame
    target_translation = data['hand_translations'][frame_idx]
    target_rotation = data['hand_rotations'][frame_idx]
    
    return apply_rigid_transform(hand_canonical_points, target_translation, target_rotation)


def transform_hand_from_frame0_to_frameT(data, hand_points_frame0, frame_idx):
    """
    Transform hand points from frame 0 pose to frame T pose.
    
    Use this if you have segmented hand points from the first frame point cloud.
    
    Args:
        data: phases_dict loaded from pickle
        hand_points_frame0: (N, 3) hand points at frame 0 (from first_frame pointcloud)
        frame_idx: target frame index
    
    Returns:
        hand_points_frameT: (N, 3) hand points at frame T
    """
    # Get initial pose (frame 0)
    init_t = data['first_frame']['hand_pose']['translation']
    init_r = data['first_frame']['hand_pose']['rotation']
    
    # Get target pose (frame T)
    target_t = data['hand_translations'][frame_idx]
    target_r = data['hand_rotations'][frame_idx]
    
    return transform_object_points(
        hand_points_frame0,
        init_t, init_r,
        target_t, target_r
    )


def transform_ball_from_frame0_to_frameT(data, ball_points_frame0, frame_idx):
    """
    Transform ball points from frame 0 pose to frame T pose.
    
    Use this if you have segmented ball points from the first frame point cloud.
    
    Args:
        data: phases_dict loaded from pickle
        ball_points_frame0: (N, 3) ball points at frame 0 (from first_frame pointcloud)
        frame_idx: target frame index
    
    Returns:
        ball_points_frameT: (N, 3) ball points at frame T
    """
    # Get initial pose (frame 0)
    init_t = data['first_frame']['ball_pose']['translation']
    init_r = data['first_frame']['ball_pose']['rotation']
    
    # Get target pose (frame T)
    target_t = data['ball_translations'][frame_idx]
    target_r = data['ball_rotations'][frame_idx]
    
    return transform_object_points(
        ball_points_frame0,
        init_t, init_r,
        target_t, target_r
    )


def generate_sphere_pointcloud(radius, num_points=500):
    """Generate a sphere point cloud centered at origin."""
    # Use fibonacci sphere for uniform distribution
    indices = np.arange(num_points, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / num_points)
    theta = np.pi * (1 + 5**0.5) * indices
    
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def generate_box_pointcloud(half_extents, num_points=300):
    """
    Generate a box point cloud centered at origin.
    
    Args:
        half_extents: [hx, hy, hz] half-extents of the box
        num_points: approximate number of points (distributed on surfaces)
    
    Returns:
        points: (N, 3) array of points on box surface
    """
    hx, hy, hz = half_extents
    points_per_face = num_points // 6
    
    all_points = []
    
    # Generate points on each face
    for axis in range(3):
        for sign in [-1, 1]:
            # Generate random points on the face
            u = np.random.uniform(-1, 1, points_per_face)
            v = np.random.uniform(-1, 1, points_per_face)
            
            if axis == 0:  # X face
                pts = np.stack([np.full(points_per_face, sign * hx), u * hy, v * hz], axis=-1)
            elif axis == 1:  # Y face
                pts = np.stack([u * hx, np.full(points_per_face, sign * hy), v * hz], axis=-1)
            else:  # Z face
                pts = np.stack([u * hx, v * hy, np.full(points_per_face, sign * hz)], axis=-1)
            
            all_points.append(pts)
    
    return np.vstack(all_points).astype(np.float32)


def reconstruct_scene_at_frame(data, frame_idx):
    """
    Reconstruct the full scene point cloud at a specific frame.
    
    For objects that move (ball), we transform their canonical shape.
    For static objects (bin, background), we keep them as-is from first frame.
    
    Args:
        data: phases_dict loaded from pickle
        frame_idx: frame index (0 to num_frames-1)
    
    Returns:
        scene_points: (N, 3) full scene point cloud
        scene_colors: (N, 3) colors
        ball_points: (M, 3) ball-only points (for visualization)
    """
    # Get first frame scene (static parts: robot, bin, floor, background)
    scene_points = data['first_frame']['pointcloud'].copy()
    scene_colors = data['first_frame']['pointcloud_colors'].copy()
    
    # Generate ball at target frame pose
    ball_points = get_ball_points_at_frame(data, frame_idx)
    ball_colors = np.ones_like(ball_points) * [1.0, 0.0, 0.0]  # Red ball
    
    # Combine (note: this adds ball, doesn't remove old ball position)
    # For better results, you'd segment and remove the ball from first frame
    combined_points = np.vstack([scene_points, ball_points])
    combined_colors = np.vstack([scene_colors, ball_colors])
    
    return combined_points, combined_colors, ball_points


# =============================================================================
# Example usage
# =============================================================================

if __name__ == "__main__":
    # Load data
    with open('test_scenes/scene_0000/phases_dict.pkl', 'rb') as f:
        data = pickle.load(f)
    
    print("=" * 60)
    print("Per-Object Transform Example")
    print("=" * 60)
    
    # =========================================================================
    # BALL TRANSFORMS
    # =========================================================================
    print("\n=== BALL ===")
    print(f"Ball radius: {data['object_properties']['radius']}")
    print(f"\nBall poses:")
    print(f"  Frame 0:  pos={data['ball_translations'][0]}")
    print(f"            rot={data['ball_rotations'][0]}")
    print(f"  Frame 39: pos={data['ball_translations'][39]}")
    print(f"            rot={data['ball_rotations'][39]}")
    
    print("\nBall center at each frame (using canonical sphere + transform):")
    for t in [0, 10, 20, 30, 39]:
        ball_pts = get_ball_points_at_frame(data, t)
        center = ball_pts.mean(axis=0)
        expected = data['ball_translations'][t]
        error = np.linalg.norm(center - expected)
        print(f"  Frame {t:2d}: center={np.round(center, 4)}, error={error:.6f}")
    
    # =========================================================================
    # ROBOT HAND TRANSFORMS
    # =========================================================================
    print("\n=== ROBOT HAND ===")
    print(f"\nHand poses:")
    print(f"  Frame 0:  pos={data['hand_translations'][0]}")
    print(f"            rot={data['hand_rotations'][0]}")
    print(f"  Frame 39: pos={data['hand_translations'][39]}")
    print(f"            rot={data['hand_rotations'][39]}")
    
    print("\nHand center at each frame (using canonical box + transform):")
    for t in [0, 10, 20, 30, 39]:
        hand_pts = get_hand_points_at_frame(data, t)
        center = hand_pts.mean(axis=0)
        expected = data['hand_translations'][t]
        error = np.linalg.norm(center - expected)
        print(f"  Frame {t:2d}: center={np.round(center, 4)}, error={error:.6f}")
    
    # =========================================================================
    # USING SEGMENTED POINTS (if you have them)
    # =========================================================================
    print("\n=== TRANSFORMING SEGMENTED POINTS ===")
    print("If you have segmented ball/hand points from first frame:")
    print()
    
    # Example: simulate having segmented ball points from first frame
    # (In practice, you'd extract these from first_frame['pointcloud'] using segmentation)
    ball_pts_frame0 = get_ball_points_at_frame(data, 0)  # simulate segmented points
    
    print("Ball: Transform from frame 0 -> frame 20")
    ball_pts_frame20 = transform_ball_from_frame0_to_frameT(data, ball_pts_frame0, frame_idx=20)
    print(f"  Frame 0 center:  {ball_pts_frame0.mean(axis=0)}")
    print(f"  Frame 20 center: {ball_pts_frame20.mean(axis=0)}")
    print(f"  Expected:        {data['ball_translations'][20]}")
    
    # Example: simulate having segmented hand points from first frame
    hand_pts_frame0 = get_hand_points_at_frame(data, 0)  # simulate segmented points
    
    print("\nHand: Transform from frame 0 -> frame 20")
    hand_pts_frame20 = transform_hand_from_frame0_to_frameT(data, hand_pts_frame0, frame_idx=20)
    print(f"  Frame 0 center:  {hand_pts_frame0.mean(axis=0)}")
    print(f"  Frame 20 center: {hand_pts_frame20.mean(axis=0)}")
    print(f"  Expected:        {data['hand_translations'][20]}")
    
    # =========================================================================
    # RECONSTRUCT FULL SCENE
    # =========================================================================
    print("\n=== RECONSTRUCT FULL SCENE AT FRAME 20 ===")
    scene_pts, scene_colors, ball_pts = reconstruct_scene_at_frame(data, 20)
    print(f"  Total scene points: {scene_pts.shape}")
    print(f"  Ball points: {ball_pts.shape}")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY: How to use transforms")
    print("=" * 60)
    print("""
1. CANONICAL SHAPE APPROACH (recommended for clean objects):
   ball_pts = get_ball_points_at_frame(data, frame_idx)
   hand_pts = get_hand_points_at_frame(data, frame_idx)

2. SEGMENTED POINTS APPROACH (if you have segmented first frame):
   ball_pts_t = transform_ball_from_frame0_to_frameT(data, ball_pts_0, t)
   hand_pts_t = transform_hand_from_frame0_to_frameT(data, hand_pts_0, t)

3. GENERIC TRANSFORM (for any object):
   new_pts = transform_object_points(
       pts, init_trans, init_rot, target_trans, target_rot
   )
""")

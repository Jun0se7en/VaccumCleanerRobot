import pybullet as p
import pybullet_data
import time
import math

# --- Init ---
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)

# --- Sàn ---
p.loadURDF("plane.urdf")

# --- Robot base ---
base_radius = 0.2
base_height = 0.1
base_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=base_radius, height=base_height)
base_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=base_radius, length=base_height, rgbaColor=[0.2, 0.5, 1, 1])

# --- Wheel shape ---
wheel_radius = 0.05
wheel_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=wheel_radius, height=0.02)
wheel_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=wheel_radius, length=0.02, rgbaColor=[0,0,0,1])

# --- Caster wheel (bánh điều hướng) ---
caster_radius = 0.05
caster_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=caster_radius, height=0.02)
caster_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=caster_radius, length=0.02, rgbaColor=[0.7,0.7,0.7,1])

# Xoay bánh để trục quay nằm ngang
wheel_orientation = p.getQuaternionFromEuler([0, math.pi/2, 0])

robot_id = p.createMultiBody(
    baseMass=2,
    baseCollisionShapeIndex=base_col,
    baseVisualShapeIndex=base_vis,
    basePosition=[0, 0, base_height/2],  # đặt thân ngay trên mặt sàn
    linkMasses=[0.2, 0.2, 0.2],
    linkCollisionShapeIndices=[wheel_col, wheel_col, caster_col],
    linkVisualShapeIndices=[wheel_vis, wheel_vis, caster_vis],
    linkPositions=[[-0.15, 0, -base_height/8], [0.15, 0, -base_height/8], [0, -0.15, -base_height/8]],  # bánh chạm đất
    linkOrientations=[wheel_orientation, wheel_orientation, wheel_orientation],
    linkInertialFramePositions=[[0,0,0],[0,0,0],[0,0,0]],
    linkInertialFrameOrientations=[[0,0,0,1],[0,0,0,1],[0,0,0,1]],
    linkParentIndices=[0,0,0],
    linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_REVOLUTE, p.JOINT_FIXED],
    linkJointAxis=[[0,0,1],[0,0,1],[0,1,1]]   # joint quay quanh Z local
)


# --- Room (walls) ---
def create_wall(x, y, dx, dy, dz):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[dx, dy, dz])
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[dx, dy, dz], rgbaColor=[0.8,0.8,0.8,1])
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[x, y, dz])

room_size = 5
wall_thickness = 0.1
wall_height = 1

# 4 tường
create_wall(0,  room_size/2, room_size/2, wall_thickness, wall_height/2)
create_wall(0, -room_size/2, room_size/2, wall_thickness, wall_height/2)
create_wall( room_size/2, 0, wall_thickness, room_size/2, wall_height/2)
create_wall(-room_size/2, 0, wall_thickness, room_size/2, wall_height/2)

# --- Obstacles ---
obstacles = []
for ox, oy in [(1,1), (-1,-1), (2,-1)]:
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.3,0.3,0.2])
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.3,0.3,0.2], rgbaColor=[0.6,0.3,0.1,1])
    obs = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[ox,oy,0.2])
    obstacles.append(obs)

# --- Dust (bẩn) ---
dusts = []
for dx, dy in [(-2,0), (1.5,0.5), (0,-2), (2,2)]:
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.05)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0.3,0.3,0.3,1])
    dust = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=[dx,dy,0.05])
    dusts.append(dust)

# --- Điều khiển ---
def control_robot(keys):
    speed = 20
    left_vel, right_vel = 0, 0

    if ord('w') in keys:   # tiến
        left_vel, right_vel = speed, speed
    if ord('s') in keys:   # lùi
        left_vel, right_vel = -speed, -speed
    if ord('a') in keys:   # quay trái
        left_vel, right_vel = -speed, speed
    if ord('d') in keys:   # quay phải
        left_vel, right_vel = speed, -speed

    p.setJointMotorControl2(robot_id, 0, p.VELOCITY_CONTROL, targetVelocity=left_vel, force=200)
    p.setJointMotorControl2(robot_id, 1, p.VELOCITY_CONTROL, targetVelocity=right_vel, force=200)

# --- Main loop ---
while True:
    keys = p.getKeyboardEvents()
    control_robot(keys)

    # Check va chạm giữa robot và bụi
    for dust in dusts[:]:
        contacts = p.getContactPoints(robot_id, dust)
        if len(contacts) > 0:
            p.removeBody(dust)
            dusts.remove(dust)
            print("Robot cleaned a dust spot!")

    p.stepSimulation()
    time.sleep(1./240.)

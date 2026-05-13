import mujoco
import mujoco.viewer
import numpy as np
import time

def controller(model, data):
    # Use the site (flange tip) instead of the body CoM for accurate control
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    
    # Generate a Cartesian velocity profile (Circular motion in XY plane)
    t = data.time
    radius = 0.3
    omega = 2.0 # rad/s
    v_des = np.array([-radius * omega * np.sin(omega * t), 
                       radius * omega * np.cos(omega * t), 
                       0.0])
    
    # Get translational Jacobian (Allocated for all 9 DOFs)
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, ee_site_id)
    
    # Slice the Jacobian to only use the 7 arm joints!
    J_arm = jacp[:, :7]
    
    # Pseudo-inverse of the 3x7 Jacobian
    J_pinv = np.linalg.pinv(J_arm)
    
    # Desired joint velocities (Now safely a 7-element array)
    q_dot_des = J_pinv @ v_des
    
    # Joint-level velocity controller (D-control only)
    Kd = 20.0
    tau = Kd * (q_dot_des - data.qvel[:7])
    
    # Apply torques, compensating for gravity and Coriolis forcesِ
    data.ctrl[:7] = tau + data.qfrc_bias[:7]

def main():
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene.xml")
    data = mujoco.MjData(model)
    
    # Move the robot out of the vertical singularity into a ready pose
    data.qpos[:7] = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785] 
    mujoco.mj_kinematics(model, data) # Update the kinematics with the new pose
    
    # Register the control callback
    mujoco.set_mjcb_control(controller)
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

if __name__ == "__main__":
    main()
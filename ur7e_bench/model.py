"""Build MuJoCo models of the UR5e/UR7e for the benchmark.

The Menagerie UR5e uses position actuators. The real arm under UR's direct torque
mode behaves differently: you command a joint torque, and the controller adds its
own gravity compensation (and partial friction compensation) on top. We therefore
build two models from the same source:

* the *nominal* model - what every model-based controller is allowed to know
  (rigid-body parameters, nominal gripper mass, no friction);
* the *plant* model   - what the simulator integrates (may add residual friction,
  an unmodeled payload, or randomized parameters).

UR publishes one kinematics/dynamics table for "UR5e/UR7e" and one joint-torque
column for UR5/UR5e/UR7e (150, 150, 150, 28, 28, 28 Nm), so the UR5e model is used
as the UR7e model.

Placeholders that must be measured or confirmed (see README):
* GRIPPER_MASS_KG - Robotiq Hand-E (seen on the lab arm, Nov 23): 1.07 kg incl.
  coupling per Robotiq's manual. The wrist-camera mount above it is NOT included
  (mass unknown); its centre of mass is an estimate.
* residual friction values in PlantParams - after UR's default friction
  compensation; to be identified on the real arm.
* ARMATURE - Menagerie's value (0.1 kg m^2), origin undocumented.
"""
from __future__ import annotations

import copy
import os
import uuid
import dataclasses
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "models" / "ur5e"
SOURCE_XML = MODEL_DIR / "ur5e_menagerie.xml"

JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
# UR max joint torques for UR5/UR5e/UR7e (Nm). UR notes the full value cannot be
# used in applications; the env clips to these.
TORQUE_LIMITS = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0])
# UR5e/UR7e max joint speed is 180 deg/s on all joints.
VELOCITY_LIMITS = np.full(6, np.pi)

GRIPPER_MASS_KG = 1.07  # Robotiq Hand-E incl. coupling (Robotiq manual, sec. 6.2); camera mount not included
GRIPPER_COM_OFFSET_M = 0.07  # along the tool z-axis from the flange (estimate).
TCP_OFFSET_M = 0.14  # flange -> fingertips; the course's Lab 5 code uses GRIPPER_LENGTH = 0.14 m
ARMATURE = 0.1

PHYSICS_DT = 0.001  # 1 kHz integration; controllers run at <= 500 Hz.


@dataclasses.dataclass
class PlantParams:
    """Parameters of the simulated *true* robot."""

    gripper_mass_kg: float = GRIPPER_MASS_KG
    extra_payload_kg: float = 0.0  # unmodeled payload at the TCP
    # Residual friction left after UR's default friction compensation.
    # PLACEHOLDERS until identified on hardware.
    viscous: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1])
    )
    coulomb: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([1.0, 1.0, 1.0, 0.2, 0.2, 0.2])
    )
    armature_scale: float = 1.0
    link_mass_scale: float = 1.0


NOMINAL = PlantParams(
    viscous=np.zeros(6), coulomb=np.zeros(6)
)  # what model-based controllers know


def _build_xml(p: PlantParams) -> str:
    tree = ET.parse(SOURCE_XML)
    root = tree.getroot()

    # Integration settings.
    option = root.find("option")
    option.set("integrator", "implicitfast")
    option.set("timestep", str(PHYSICS_DT))

    # Joint defaults: armature, no position-servo actuators.
    default_joint = root.find("./default/default[@class='ur5e']/joint")
    default_joint.set("armature", str(ARMATURE * p.armature_scale))

    # Per-joint friction (plant only).
    for i, name in enumerate(JOINT_NAMES):
        j = root.find(f".//joint[@name='{name}']")
        j.set("damping", str(float(p.viscous[i])))
        j.set("frictionloss", str(float(p.coulomb[i])))

    # Scale link masses if requested (domain randomization).
    if p.link_mass_scale != 1.0:
        for inert in root.iter("inertial"):
            m = float(inert.get("mass"))
            inert.set("mass", str(m * p.link_mass_scale))
            di = np.array([float(v) for v in inert.get("diaginertia").split()])
            inert.set("diaginertia", " ".join(str(v) for v in di * p.link_mass_scale))

    # Gripper (+ optional unmodeled payload) as a rigid body on the flange.
    wrist3 = root.find(".//body[@name='wrist_3_link']")
    site = wrist3.find("site[@name='attachment_site']")
    tool = ET.SubElement(
        wrist3, "body", name="tool", pos=site.get("pos"), quat=site.get("quat")
    )
    mg = p.gripper_mass_kg
    r, h = 0.04, 0.12  # cylinder approximation of the gripper
    ixx = mg * (3 * r * r + h * h) / 12
    izz = mg * r * r / 2
    ET.SubElement(
        tool,
        "inertial",
        mass=str(mg),
        pos=f"0 0 {GRIPPER_COM_OFFSET_M}",
        diaginertia=f"{ixx} {ixx} {izz}",
    )
    if p.extra_payload_kg > 0:
        payload = ET.SubElement(tool, "body", name="payload", pos=f"0 0 {TCP_OFFSET_M}")
        mp = p.extra_payload_kg
        ET.SubElement(
            payload, "inertial", mass=str(mp), pos="0 0 0",
            diaginertia=f"{1e-3*mp} {1e-3*mp} {1e-3*mp}",
        )
    ET.SubElement(tool, "site", name="tcp", pos=f"0 0 {TCP_OFFSET_M}", size="0.01")

    # Replace position servos with torque motors (ctrl = applied joint torque).
    actuator = root.find("actuator")
    for child in list(actuator):
        actuator.remove(child)
    for name, lim in zip(JOINT_NAMES, TORQUE_LIMITS):
        ET.SubElement(
            actuator, "motor", name=name.replace("_joint", ""), joint=name,
            ctrlrange=f"{-lim} {lim}",
        )

    # Keyframe ctrl no longer matches actuator semantics.
    for key in root.iter("key"):
        if "ctrl" in key.attrib:
            del key.attrib["ctrl"]

    return ET.tostring(root, encoding="unicode")


def build_model(p: PlantParams | None = None) -> mujoco.MjModel:
    """Compile a model. Meshes are resolved relative to models/ur5e/."""
    p = p or PlantParams()
    xml = _build_xml(p)
    # Write next to the meshes so meshdir="assets" resolves. One file per process
    # and call: a shared file let parallel runs read each other's (or a half-written)
    # model. Removed right after compiling.
    path = MODEL_DIR / f"_generated_{os.getpid()}_{uuid.uuid4().hex[:8]}.xml"
    path.write_text(xml)
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)
    return model


def nominal_model(gravity: bool = True) -> mujoco.MjModel:
    """The model controllers may use. gravity=False gives the gravity-free
    dynamics needed because UR's direct_torque already adds gravity."""
    m = build_model(copy.deepcopy(NOMINAL))
    if not gravity:
        m.opt.gravity[:] = 0.0
    return m


HOME_Q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
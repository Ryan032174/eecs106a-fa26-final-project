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
  coupling per Robotiq's manual; the wrist-camera mount above it is NOT included (mass unknown).
* Hand-E housing inertia and contact geometry are supplied approximations;
  confirm the mounting and TCP on the lab arm.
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
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "models" / "ur5e"
SOURCE_XML = MODEL_DIR / "ur5e_menagerie.xml"
GRIPPER_DIR = MODEL_DIR.parent / "robotiq_hande"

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

# Gripper: the supplied Hand-E model (models/robotiq_hande: geometry, housing and finger
# inertias; its bodies sum to HANDE_SOURCE_MASS_KG) scaled to Robotiq's 1.07 kg incl. coupling.
GRIPPER_MASS_KG = 1.07  # Robotiq Hand-E incl. coupling (Robotiq manual, sec. 6.2); camera mount not included
HANDE_SOURCE_MASS_KG = 1.0  # total mass of the bodies in models/robotiq_hande/hande.xml
TCP_OFFSET_M = 0.135  # flange -> fingertips, the supplied model's tcp site (Lab 5 code uses 0.14 m)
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
    # Velocity-servo deviations from nominal, for robustness sweeps only (training and the frozen
    # benchmark use the defaults): bandwidth x scale (time constant / scale) and transport delay
    # in 2 ms stream steps (None = env.SERVO_DELAY_STEPS).
    servo_bandwidth_scale: float = 1.0
    servo_delay_steps: int | None = None


NOMINAL = PlantParams(
    viscous=np.zeros(6), coulomb=np.zeros(6)
)  # what model-based controllers know


def _mount_gripper(root: ET.Element, tool: ET.Element, mass_kg: float) -> None:
    """Mount the supplied Hand-E rigidly open for six-axis tracking.

    Keep finger bodies/inertias and geometry, but omit sliding joints and their
    coupling/actuation. The untouched standalone source retains those features.
    Namespace its assets/defaults to avoid the arm's visual/collision classes.
    """
    gripper = ET.parse(GRIPPER_DIR / "hande.xml").getroot()
    for element in gripper.iter():
        for attr in ("name", "class", "childclass", "mesh", "material"):
            if attr in element.attrib and not (element.tag == "site" and attr == "name"):
                element.set(attr, "hande_" + element.get(attr))
    for mesh in gripper.findall("./asset/mesh"):
        mesh.set("file", "robotiq_hande/assets/" + mesh.get("file"))
    root.find("asset").extend(gripper.find("asset"))
    root.find("default").extend(gripper.find("default"))
    housing = gripper.find("./worldbody/body")
    for body in housing.iter("body"):
        for joint in list(body.findall("joint")):
            body.remove(joint)
        inertial = body.find("inertial")
        scale = mass_kg / HANDE_SOURCE_MASS_KG
        inertial.set("mass", str(float(inertial.get("mass")) * scale))
        inertia = np.fromstring(inertial.get("diaginertia"), sep=" ") * scale
        inertial.set("diaginertia", " ".join(map(str, inertia)))
    housing.find("site[@name='tcp']").set("size", "0.01")
    tool.append(housing)


def _build_xml(p: PlantParams) -> str:
    tree = ET.parse(SOURCE_XML)
    root = tree.getroot()
    # Resolve both components beneath models/, keeping exported paths portable.
    root.find("compiler").set("meshdir", "..")
    for mesh in root.findall("./asset/mesh"):
        mesh.set("file", "ur5e/assets/" + mesh.get("file"))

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

    # Hand-E (+ optional unmodeled payload) mounted in the flange frame.
    wrist3 = root.find(".//body[@name='wrist_3_link']")
    site = wrist3.find("site[@name='attachment_site']")
    tool = ET.SubElement(
        wrist3, "body", name="tool", pos=site.get("pos"), quat=site.get("quat")
    )
    _mount_gripper(root, tool, p.gripper_mass_kg)
    if p.extra_payload_kg > 0:
        payload = ET.SubElement(tool, "body", name="payload", pos=f"0 0 {TCP_OFFSET_M}")
        mp = p.extra_payload_kg
        ET.SubElement(
            payload, "inertial", mass=str(mp), pos="0 0 0",
            diaginertia=f"{1e-3*mp} {1e-3*mp} {1e-3*mp}",
        )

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
    import mujoco  # XML export/model inspection can work without native bindings.
    p = p or PlantParams()
    xml = _build_xml(p)
    # Write in models/ur5e so meshdir=".." resolves. One file per process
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

# The lab tuck pose (r2d2, /joint_states on Dec 4 reordered to the model's joint order:
# pan, lift, elbow, wrist 1, wrist 2, wrist 3). The arm rests here between sessions. The base is
# kept at its measured 4.728 rad (= HOME_Q's base + 2*pi) so the hardware node applies no
# whole-turn offset at all; the elbow is on the opposite branch from HOME_Q (-1.43 vs +1.57).
# The tool points straight down here as at HOME_Q, so the same figure-8 fits around it
# (references.figure_eight_tuck, task "figure8_tuck").
TUCK_Q = np.array([4.728157997131348, -1.848821302453512, -1.4262396097183228,
                   -1.4047333014062424, 1.5824413299560547, -3.1386759916888636])

"""All dimensions of the 3D-printed head mount, in ONE place (millimetres, degrees, grams).

Edit a value here, then run `python3 build.py` (new STLs), `python3 check.py` (fit / collisions) and
`python3 render.py` (pictures). Nothing else needs to be touched.

Frames used everywhere:
    CAR  frame: origin on the pan axis, on the TOP surface of the acrylic plate; x forward, y left, z up.
    PAN  frame: origin on the pan axis, on the top surface of the yoke base; turns with the pan servo.
    TILT frame: origin on the tilt axis, in the middle of the cradle (y = 0); x = optical axis of the camera.

Values marked MEASURE are estimates from pictures / usual datasheets: check them with a caliper before printing
(the list is in README.md, "Measure before printing").
"""
from dataclasses import dataclass, field


@dataclass
class Params:
    # ---------------------------------------------------------------- printer
    bed_x: float = 220.0
    bed_y: float = 220.0
    bed_z: float = 200.0
    nozzle: float = 0.4
    clearance: float = 0.2            # gap per side around a part that must slide in (servo body, board)
    wall: float = 2.4                 # general wall thickness (6 perimeters of 0.4)

    # ---------------------------------------------------------------- what we want
    lens_height: float = 180.0        # camera lens above the FLOOR when it looks horizontally
    plate_top_z: float = 50.0         # MEASURE: floor -> top surface of the acrylic plate under the head

    # ---------------------------------------------------------------- SG90 / 9 g servo (MEASURE yours)
    servo_len: float = 22.8           # body length (along the mounting tabs)
    servo_wid: float = 12.2           # body width
    servo_tab_z: float = 15.9         # bottom of the body -> underside of the mounting tabs
    servo_tab_span: float = 32.3      # tip to tip of the tabs
    servo_tab_t: float = 2.5          # tab thickness
    servo_tab_holes: float = 27.8     # distance between the two tab holes
    servo_shaft_off: float = 5.5      # output shaft from the middle of the body, along the length
    servo_top_above_tab: float = 6.8      # top of the case above the tab underside
    servo_turret_above_tab: float = 10.9  # top of the round gearbox turret above the tab underside
    servo_turret_r: float = 5.9
    servo_horn_top_above_tab: float = 15.4  # MEASURE: top face of a horn pushed on the shaft, above the tab underside
    servo_screw_pilot: float = 1.8    # hole for the servo's own screws / an M2 screw cutting its thread
    m2_clear: float = 2.3             # hole an M2 screw passes through freely

    # servo horn (the white arm). The recess takes a single or a double arm.
    horn_hub_d: float = 7.2           # MEASURE: round centre of the horn
    horn_tip_d: float = 4.2           # MEASURE: width of the arm at its last hole
    horn_len: float = 16.5            # MEASURE: centre -> end of ONE arm
    horn_recess: float = 1.6          # depth of the pocket that keys the horn (about the arm thickness)
    horn_slot_from: float = 4.5       # screw slot along the arm: start / end radius, width
    horn_slot_to: float = 15.0
    horn_slot_w: float = 2.3
    horn_centre_d: float = 2.6        # hole for the small centre screw (pan)
    horn_centre_head_d: float = 5.4   # counterbore for its head

    # ---------------------------------------------------------------- mast (fixed to the chassis)
    base_hole_spacing: float = 29.0   # MEASURE: the two M3 holes of the old pan-servo frame (left-right)
    base_hole_d: float = 3.4
    base_hole_slot: float = 1.5       # the holes are slots: +- this much play on the spacing
    foot_t: float = 4.0
    foot_half_w: float = 21.0
    gusset_h: float = 26.0
    col_inner_w: float = 14.0         # inside width of the column (servo body 12.2 + nut room)
    col_nut_room: float = 3.6         # tab hole centre -> inner wall
    seat_t: float = 4.0               # plate the pan servo's tabs rest on
    col_open_h: float = 26.0          # front of the column left open under the seat (servo body + wire)
    wire_exit_w: float = 11.0         # hole at the foot of the column for the pan servo wire and plug
    wire_exit_h: float = 7.0

    # ---------------------------------------------------------------- pan yoke (on the pan servo horn)
    yoke_base_t: float = 4.0
    cam_pan_arm: float = 10.0         # tilt axis in front of the pan axis  -> software cam_pan_arm_cm
    tilt_axis_h: float = 26.0         # tilt axis above the top of the yoke base
    cheek_t: float = 3.2
    cheek_margin: float = 3.2         # material around the tilt servo window
    pivot_gap: float = 0.5            # play between the cradle and the pivot cheek
    pivot_hole_d: float = 3.4         # the M3 pivot screw turns freely in the cheek
    pivot_pilot_d: float = 2.8        # ... and cuts its thread in the cradle
    pivot_screw_len: float = 8.0      # M3x8 from the kit
    rib_t: float = 1.8

    # ---------------------------------------------------------------- tilt cradle (camera, + sensor in option A)
    cradle_inner_half: float = 13.5   # half the free width between the arms (camera board 25 + 2 x 1)
    arm_l_t: float = 3.6              # arm on the tilt servo side (holds the horn)
    arm_r_t: float = 5.0              # arm on the pivot side (the pivot screw threads into it)
    arm_half_h: float = 7.0
    plate_t: float = 2.4
    plate_front_x: float = 10.0       # front face of the camera plate, in front of the tilt axis
    plate_below: float = 12.0         # plate extent below / above the optical axis
    plate_above: float = 16.5

    # Raspberry Pi Camera Module 3 (board 25 x 24, four 2.2 mm holes: 21 mm apart, two rows 12.5 mm apart)
    cam_hole_dx: float = 21.0
    cam_hole_dz: float = 12.5
    cam_lens_above_lower_holes: float = 0.0   # MEASURE: lens centre is level with the lower hole row
    cam_board_w: float = 25.0
    cam_board_h: float = 24.0
    cam_board_below_lower_holes: float = 9.5
    cam_window: float = 13.5          # opening for the lens block (about 12 mm on the CM3): width, and depth below the axis
    cam_window_top: float = 9.0       # v2.1: the opening reaches this far ABOVE the optical axis (not 6.75): the lens may
                                      # sit up to ~3 mm above the lower hole row (photo: ~1.5 mm) and still pass
    cam_boss_d: float = 5.0
    cam_boss_h: float = 1.2           # the board sits this far behind the plate
    cam_fix: str = "pegs+screws"      # "pegs+screws": 2 printed pegs (repeatable position) + 2 M2 screws; "screws": 4 holes
    cam_peg_d: float = 1.9
    cam_peg_len: float = 2.4
    cam_pupil_above_board: float = 5.5   # estimated optical centre of the lens above the board

    # HC-SR04 (board 45 x 20, two 16 mm cans 26 mm apart, 4 corner holes)
    sonar_board_w: float = 45.0
    sonar_board_h: float = 20.0
    sonar_can_d: float = 16.0
    sonar_can_spacing: float = 26.0   # MEASURE (25.5 .. 26.5 depending on the maker)
    sonar_can_h: float = 12.0         # cans above the board
    sonar_hole_dx: float = 42.5       # MEASURE: corner hole pattern
    sonar_hole_dz: float = 17.0
    sonar_screw_pilot: float = 1.3    # the kit's M1.4 x 6 self-tapping screws
    sonar_can_clear: float = 0.25     # per side around a can
    sonar_xtal_w: float = 13.0        # slot between the cans for the crystal on the front of the board
    sonar_xtal_h: float = 6.0
    sonar_rear_room: float = 3.5      # parts / header behind the board
    sonar_plug_len: float = 22.0      # header pins + jumper-wire plug + the bend of the wires, beyond the board edge
    module_top_z: float = 17.0        # MEASURE: top of the LED / buzzer modules above the acrylic plate

    # option A: sensor on the tilt cradle, above the camera
    a_sonar_z: float = 27.0           # sensor centre above the optical axis
    a_plate_half_w: float = 23.6      # must pass between the two cheeks of the yoke when the head tilts back

    # option B: sensor on the pan stage (never tilts), hanging in front of the mast under the camera
    b_sonar_drop: float = 40.0        # sensor centre below the top of the yoke base
    b_sonar_board_rear_x: float = 21.0   # rear face of the sensor board, in front of the pan axis
    b_plate_half_w: float = 25.0
    b_tab_t: float = 4.0              # tab screwed UNDER the yoke base (an M3x8 from above cuts its thread in it)
    b_tab_half_w: float = 13.0
    b_tab_from_x: float = 7.5         # stays clear of the pan servo's turret
    b_screw_xy: tuple = (12.5, 9.0)   # the two M3 screws of the bracket (x, +-y) in the PAN frame
    m3_clear: float = 3.3

    # ---------------------------------------------------------------- masses (g) and densities (g/cm3)
    mass_servo: float = 9.0
    mass_camera: float = 4.0          # Camera Module 3 board (cable not counted)
    mass_sonar: float = 8.7
    mass_screws_head: float = 3.0     # all the small screws of the head
    density: dict = field(default_factory=lambda: {"PLA": 1.24, "PETG": 1.27})
    youngs_gpa: dict = field(default_factory=lambda: {"PLA": 3.3, "PETG": 2.0})   # printed, along the layers
    print_fill: float = 0.85          # printed mass / solid mass (4 perimeters, 30 % infill, thin walls)

    # ---------------------------------------------------------------- car (for the stability numbers only)
    car_mass: float = 780.0           # MEASURE (kitchen scale), with batteries and the present head
    car_cg_h: float = 45.0            # ESTIMATE: centre of gravity above the floor today
    wheelbase: float = 170.0          # from pi/car/config.py
    track: float = 150.0
    cg_from_rear_frac: float = 0.6    # ESTIMATE: CG at 60 % of the wheelbase from the single rear wheel
    old_head_mass: float = 40.0       # ESTIMATE: present head (2 servos, acrylic, camera)
    old_head_cg_h: float = 80.0

    # ================================================================ derived values (do not edit)
    @property
    def pocket_len(self):
        return self.servo_len + 2 * self.clearance

    @property
    def pocket_wid(self):
        return self.servo_wid + 2 * self.clearance

    @property
    def yoke_bottom_above_seat(self):
        """Underside of the yoke base above the pan servo's seat (the horn sits in a recess)."""
        return self.servo_horn_top_above_tab - self.horn_recess

    @property
    def stack(self):
        """Seat of the pan servo -> tilt axis (= lens height when looking horizontally)."""
        return self.yoke_bottom_above_seat + self.yoke_base_t + self.tilt_axis_h

    @property
    def seat_z(self):
        """Height of the pan servo's seat above the acrylic plate = 'mast height'."""
        return self.lens_height - self.plate_top_z - self.stack

    @property
    def yoke_top_z(self):
        """Top of the yoke base above the acrylic plate (origin of the PAN frame in the CAR frame)."""
        return self.seat_z + self.yoke_bottom_above_seat + self.yoke_base_t

    # column of the mast (CAR frame x)
    @property
    def pan_body_cx(self):
        return -self.servo_shaft_off          # the pan servo's body is behind its shaft

    @property
    def col_x0(self):                         # outer rear face
        return self.pan_body_cx - self.servo_tab_holes / 2 - self.col_nut_room - self.wall

    @property
    def col_x1(self):                         # outer front face
        return self.pan_body_cx + self.servo_tab_holes / 2 + self.col_nut_room

    @property
    def col_half_w(self):
        return self.col_inner_w / 2 + self.wall

    @property
    def mast_sweep_r(self):
        """Radius (around the pan axis) of the front corners of the column: what the option-B bracket must clear."""
        return (self.col_x1 ** 2 + self.col_half_w ** 2) ** 0.5

    # cradle / yoke (y positions, PAN or TILT frame)
    @property
    def arm_l_out(self):
        return self.cradle_inner_half + self.arm_l_t

    @property
    def arm_r_out(self):
        return -(self.cradle_inner_half + self.arm_r_t)

    @property
    def cheek_l_out(self):
        """Outer face of the tilt-servo cheek: the servo goes in shaft first, the shaft side of its tabs rests here."""
        return self.arm_l_out - self.horn_recess + self.servo_horn_top_above_tab - self.servo_tab_t

    @property
    def cheek_l_in(self):
        return self.cheek_l_out - self.cheek_t

    @property
    def cheek_r_in(self):
        return self.arm_r_out - self.pivot_gap

    @property
    def cheek_r_out(self):
        return self.cheek_r_in - self.cheek_t

    @property
    def tilt_body_cz(self):
        """Centre of the tilt servo's body above the yoke base (the body hangs below its shaft)."""
        return self.tilt_axis_h - self.servo_shaft_off

    # camera (TILT frame)
    @property
    def cam_board_front_x(self):
        return self.plate_front_x - self.plate_t - self.cam_boss_h

    @property
    def cam_lens_arm(self):
        """Lens (optical centre) in front of the tilt axis -> software cam_lens_arm_cm."""
        return self.cam_board_front_x + self.cam_pupil_above_board

    # sensor (option B, PAN frame)
    @property
    def b_plate_rear_x(self):
        return self.b_sonar_board_rear_x + 1.6

    @property
    def b_plate_front_x(self):
        return self.b_plate_rear_x + self.plate_t

    @property
    def b_sonar_front_x(self):
        """Front of the transducers (where distances are measured from), in front of the pan axis."""
        return self.b_plate_rear_x + self.sonar_can_h

    @property
    def b_header_dir(self):
        """Option B: -1 = sensor mounted with its pins DOWN (enough room above the LED / buzzer modules), +1 = pins UP."""
        low = self.yoke_top_z - self.b_sonar_drop - self.sonar_board_h / 2 - self.sonar_plug_len
        return -1 if low > self.module_top_z + 5.0 else 1

    @property
    def a_sonar_front_x(self):
        """Option A: front of the transducers in front of the tilt axis."""
        return self.plate_front_x - self.plate_t + self.sonar_can_h


def make(lens_height=None, **over):
    p = Params()
    if lens_height is not None:
        p.lens_height = float(lens_height)
    for k, v in over.items():
        if not hasattr(p, k):
            raise KeyError(k)
        setattr(p, k, v)
    return p


RECOMMENDED_LENS_HEIGHT = 180.0
VERSION = "2.1"                        # final head, option A (camera + HC-SR04 on the tilting cradle)
MAST_HEIGHTS = (150.0, 180.0, 200.0)   # lens heights for which a mast STL is exported
